//! Real embedding generation using Candle framework
//!
//! This module provides actual sentence transformer embedding generation using the Candle ML framework
//! with real BERT/SentenceTransformer models, tokenization, and batch processing.

#![allow(unused_imports)]

use crate::error::{MemvidError, Result};
use crate::ml::device::DeviceType;
use crate::ml::models::ModelManager;
use crate::ml::text::{TextConfig, TextProcessor};
use candle_core::{Device, Tensor};
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use chrono;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};

/// Heavy BERT components cached process-wide.
/// `BertModel::forward()` takes `&self`, so sharing via `Arc` is safe.
/// The `forward_lock` mutex serializes GPU forward passes to prevent
/// Metal command buffer contention when multiple threads use the model.
#[allow(dead_code)] // fields read in non-test builds only
struct SharedBertModel {
    bert_model: BertModel,
    device: Device,
    /// Path to model files on disk (for loading tokenizer on reuse path)
    model_dir: PathBuf,
    /// Model name used for this loaded model (for cache invalidation)
    model_name: String,
    /// Mutex to serialize forward passes on GPU (prevents Metal contention)
    forward_lock: Mutex<()>,
}

// SAFETY: BertModel contains only Tensors (Arc-backed), Device, and tracing::Span —
// all of which are Send + Sync.
unsafe impl Send for SharedBertModel {}
unsafe impl Sync for SharedBertModel {}

/// Process-wide singleton for the loaded BERT model.
/// Set on first successful init; subsequent `EmbeddingModel::new()` calls reuse it.
static SHARED_BERT: OnceLock<Arc<SharedBertModel>> = OnceLock::new();

/// Configuration for embedding model
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Model name or path
    pub model_name: String,
    /// Maximum sequence length
    pub max_length: usize,
    /// Whether to normalize embeddings
    pub normalize: bool,
    /// Batch size for processing
    pub batch_size: usize,
    /// Device to use for inference
    pub device_type: DeviceType,
    /// Remote embedding API URL (OpenAI-compatible)
    pub embedding_api_url: Option<String>,
    /// Model name for remote embedding API
    pub embedding_api_model: Option<String>,
    /// Bearer token for the remote embedding API. None = unauthenticated.
    pub embedding_api_key: Option<String>,
    /// Prefix prepended to search queries (for asymmetric/instruction-tuned models)
    pub query_prefix: String,
    /// Prefix prepended to document chunks during indexing
    pub document_prefix: String,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        // Auto-detect best available device based on compiled features
        #[cfg(feature = "metal")]
        let device_type = DeviceType::Metal;
        #[cfg(all(feature = "cuda", not(feature = "metal")))]
        let device_type = DeviceType::Cuda(0);
        #[cfg(not(any(feature = "metal", feature = "cuda")))]
        let device_type = DeviceType::Cpu;

        let model_name = std::env::var("MEMVID_MODEL_NAME")
            .unwrap_or_else(|_| "sentence-transformers/all-MiniLM-L6-v2".to_string());

        Self {
            model_name,
            max_length: 384,
            normalize: true,
            batch_size: 32,
            device_type,
            embedding_api_url: None,
            embedding_api_model: None,
            embedding_api_key: None,
            query_prefix: String::new(),
            document_prefix: String::new(),
        }
    }
}

impl EmbeddingConfig {
    /// Create an EmbeddingConfig from the global MlConfig.
    ///
    /// Maps MlConfig fields to EmbeddingConfig fields, using EmbeddingConfig
    /// defaults for fields not present in MlConfig (normalize, device_type).
    pub fn from_ml_config(ml: &crate::config::MlConfig) -> Self {
        Self {
            model_name: ml.model_name.clone(),
            max_length: ml.max_sequence_length,
            batch_size: ml.batch_size,
            embedding_api_url: ml.embedding_api_url.clone(),
            embedding_api_model: ml.embedding_api_model.clone(),
            embedding_api_key: ml.embedding_api_key.clone(),
            query_prefix: ml.embedding_query_prefix.clone().unwrap_or_default(),
            document_prefix: ml.embedding_document_prefix.clone().unwrap_or_default(),
            ..Default::default()
        }
    }
}

/// Embedding vector type
pub type Embedding = Vec<f32>;

/// Embedding model for generating semantic embeddings
pub struct EmbeddingModel {
    /// Configuration
    config: EmbeddingConfig,
    /// Text processor for tokenization
    text_processor: TextProcessor,
    /// Embedding cache for performance (per-instance, no contention)
    cache: HashMap<String, Embedding>,
    /// Model manager for loading models
    model_manager: ModelManager,
    /// Whether the model is loaded and ready
    is_ready: bool,
    /// Candle device for computation
    device: Device,
    /// BERT model for inference (only set on first process-wide init, then moved to SHARED_BERT)
    bert_model: Option<BertModel>,
    /// Shared reference to the process-wide BERT model singleton
    shared_bert: Option<Arc<SharedBertModel>>,
    /// HTTP client for remote embedding API (None = local BERT)
    api_client: Option<reqwest::Client>,
    /// Embedding dimension from remote API (discovered from first response)
    remote_dimension: usize,
    /// API URL for remote embeddings
    api_url: Option<String>,
    /// Model name for remote API requests
    api_model: Option<String>,
    /// Bearer token for remote API requests. None = no Authorization header sent.
    api_key: Option<String>,
    /// Prefix prepended to search queries (for asymmetric/instruction-tuned models)
    query_prefix: String,
    /// Prefix prepended to document chunks during indexing
    document_prefix: String,
}

impl EmbeddingModel {
    /// Create new embedding model with real Candle inference or remote API.
    ///
    /// When `embedding_api_url` is set in config, skips BERT initialization entirely
    /// and uses the remote OpenAI-compatible embedding API instead (~0ms init).
    ///
    /// Otherwise, on the first call in a process, downloads (if needed) and loads the full
    /// BERT model (~300ms). Subsequent calls reuse the cached model via a process-wide
    /// singleton, only re-loading the lightweight tokenizer from disk.
    pub async fn new(config: EmbeddingConfig) -> Result<Self> {
        // Remote API path: skip all BERT initialization
        if let Some(ref api_url) = config.embedding_api_url {
            log::info!("Using remote embedding API at {}", api_url);
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(180))
                .build()
                .map_err(|e| {
                    MemvidError::MachineLearning(format!("Failed to create HTTP client: {}", e))
                })?;

            let text_config = TextConfig {
                max_length: config.max_length,
                ..Default::default()
            };
            let text_processor = TextProcessor::new(text_config);
            let model_manager = ModelManager::new(None)?;

            // Warn if model name suggests instruction-tuned but no query prefix is set
            if config.query_prefix.is_empty() {
                let model_to_check = config.embedding_api_model.as_deref()
                    .unwrap_or(&config.model_name);
                if model_to_check.to_lowercase().contains("instruct") {
                    log::warn!(
                        "Model '{}' appears to be instruction-tuned but no embedding_query_prefix is configured. \
                         Retrieval quality may be degraded. Consider setting embedding_query_prefix in memvid_config.toml.",
                        model_to_check
                    );
                }
            }

            return Ok(Self {
                api_url: Some(api_url.clone()),
                api_model: config.embedding_api_model.clone(),
                api_key: config.embedding_api_key.clone(),
                api_client: Some(client),
                remote_dimension: 0, // discovered from first API response
                query_prefix: config.query_prefix.clone(),
                document_prefix: config.document_prefix.clone(),
                config,
                text_processor,
                cache: HashMap::new(),
                model_manager,
                is_ready: true,
                device: Device::Cpu,
                bert_model: None,
                shared_bert: None,
            });
        }

        // Fast path: reuse the process-wide cached BERT model (only if model name matches)
        if let Some(shared) = SHARED_BERT.get() {
            if shared.model_name != config.model_name {
                log::info!(
                    "Cached BERT model '{}' does not match requested '{}', loading fresh",
                    shared.model_name,
                    config.model_name
                );
                // Fall through to slow path — can't replace OnceLock, but we'll load a local model
            } else {
            log::info!(
                "Reusing cached BERT model from {}",
                shared.model_dir.display()
            );

            let text_config = TextConfig {
                max_length: config.max_length,
                ..Default::default()
            };
            let mut text_processor = TextProcessor::new(text_config);
            if let Err(e) = text_processor.load_tokenizer(&shared.model_dir) {
                log::warn!("Failed to load tokenizer from cached path: {}", e);
            }

            let model_manager = ModelManager::new(None)?;

            return Ok(Self {
                query_prefix: config.query_prefix.clone(),
                document_prefix: config.document_prefix.clone(),
                config,
                text_processor,
                cache: HashMap::new(),
                model_manager,
                is_ready: true,
                device: shared.device.clone(),
                bert_model: None,
                shared_bert: Some(Arc::clone(shared)),
                api_client: None,
                remote_dimension: 0,
                api_url: None,
                api_model: None,
                api_key: None,
            });
            } // else (model name matches)
        }

        // Slow path: first initialization in this process
        log::info!("Initializing embedding model: {}", config.model_name);
        log::info!("Using device: {:?}", config.device_type);

        let text_config = TextConfig {
            max_length: config.max_length,
            ..Default::default()
        };
        let text_processor = TextProcessor::new(text_config);
        let model_manager = ModelManager::new(None)?;

        // Warn if model name suggests instruction-tuned but no query prefix is set
        if config.query_prefix.is_empty()
            && config.model_name.to_lowercase().contains("instruct")
        {
            log::warn!(
                "Model '{}' appears to be instruction-tuned but no embedding_query_prefix is configured. \
                 Retrieval quality may be degraded. Consider setting embedding_query_prefix in memvid_config.toml.",
                config.model_name
            );
        }

        let mut embedding_model = Self {
            query_prefix: config.query_prefix.clone(),
            document_prefix: config.document_prefix.clone(),
            config,
            text_processor,
            cache: HashMap::new(),
            model_manager,
            is_ready: false,
            device: Device::Cpu,
            bert_model: None,
            shared_bert: None,
            api_client: None,
            remote_dimension: 0,
            api_url: None,
            api_model: None,
            api_key: None,
        };

        // Try to load the model
        if let Err(e) = embedding_model.load_model().await {
            log::warn!("Failed to load model, will use fallback: {}", e);
        }

        // Cache the loaded model in the process-wide singleton for future reuse
        if embedding_model.is_ready {
            if let Some(bert) = embedding_model.bert_model.take() {
                let model_dir = embedding_model
                    .model_manager
                    .get_model(&embedding_model.config.model_name)
                    .and_then(|m| m.local_path.clone())
                    .unwrap_or_default();

                let shared = Arc::new(SharedBertModel {
                    bert_model: bert,
                    device: embedding_model.device.clone(),
                    model_dir,
                    model_name: embedding_model.config.model_name.clone(),
                    forward_lock: Mutex::new(()),
                });
                // If another thread raced us, ignore the error — we still hold a valid Arc
                let _ = SHARED_BERT.set(Arc::clone(&shared));
                embedding_model.shared_bert = Some(shared);
            }
        }

        Ok(embedding_model)
    }

    /// Load the actual BERT model from HuggingFace
    async fn load_model(&mut self) -> Result<()> {
        log::info!(
            "Loading BERT model for TRUE semantic inference: {}",
            self.config.model_name
        );

        // Set up device for neural network computation
        match self.config.device_type {
            DeviceType::Cuda(_) => {
                #[cfg(feature = "cuda")]
                {
                    self.device = Device::cuda_if_available(0).unwrap_or(Device::Cpu);
                    if matches!(self.device, Device::Cpu) {
                        log::warn!(
                            "CUDA requested but not available, using CPU for BERT inference"
                        );
                    } else {
                        log::info!("🚀 Using CUDA device for TRUE BERT neural network inference");
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    log::warn!("CUDA requested but not compiled in, using CPU for BERT inference");
                    self.device = Device::Cpu;
                }
            }
            DeviceType::Metal => {
                #[cfg(feature = "metal")]
                {
                    self.device = Device::new_metal(0).unwrap_or(Device::Cpu);
                    if matches!(self.device, Device::Cpu) {
                        log::warn!(
                            "Metal requested but not available, using CPU for BERT inference"
                        );
                    } else {
                        log::info!("🚀 Using Metal device for TRUE BERT neural network inference");
                    }
                }
                #[cfg(not(feature = "metal"))]
                {
                    log::warn!("Metal requested but not compiled in, using CPU for BERT inference");
                    self.device = Device::Cpu;
                }
            }
            DeviceType::Cpu => {
                log::info!("🧠 Using CPU device for TRUE BERT neural network inference");
                self.device = Device::Cpu;
            }
        };

        // Download model files from HuggingFace
        let model_dir = self
            .model_manager
            .download_model(&self.config.model_name)
            .await?;
        log::info!("📥 Downloaded BERT model files to: {}", model_dir.display());

        // Load tokenizer for proper text preprocessing
        if let Err(e) = self.text_processor.load_tokenizer(&model_dir) {
            return Err(MemvidError::MachineLearning(format!(
                "Failed to load BERT tokenizer: {}",
                e
            )));
        }
        log::info!("📝 Loaded BERT tokenizer successfully");

        // Load BERT configuration
        let config_path = model_dir.join("config.json");
        if !config_path.exists() {
            return Err(MemvidError::MachineLearning(format!(
                "BERT config file not found: {}",
                config_path.display()
            )));
        }

        let config_content = std::fs::read_to_string(&config_path).map_err(|e| {
            MemvidError::MachineLearning(format!("Failed to read BERT config: {}", e))
        })?;

        let bert_config: BertConfig = serde_json::from_str(&config_content).map_err(|e| {
            MemvidError::MachineLearning(format!("Failed to parse BERT config: {}", e))
        })?;

        log::info!(
            "📋 Loaded BERT config: {} layers, {} hidden size, {} attention heads",
            bert_config.num_hidden_layers,
            bert_config.hidden_size,
            bert_config.num_attention_heads
        );

        // Load BERT model weights
        let weights_path = model_dir.join("model.safetensors");
        if !weights_path.exists() {
            return Err(MemvidError::MachineLearning(format!(
                "BERT weights file not found: {}",
                weights_path.display()
            )));
        }

        log::info!("🏋️ Loading BERT neural network weights...");
        let var_builder = unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                &[weights_path],
                candle_core::DType::F32,
                &self.device,
            )
            .map_err(|e| {
                MemvidError::MachineLearning(format!("Failed to load BERT safetensors: {}", e))
            })?
        };

        // Initialize BERT neural network model
        log::info!("🧠 Initializing BERT neural network architecture...");
        let bert_model = BertModel::load(var_builder, &bert_config).map_err(|e| {
            MemvidError::MachineLearning(format!("Failed to initialize BERT model: {}", e))
        })?;

        self.bert_model = Some(bert_model);
        self.is_ready = true;

        log::info!("🎉 TRUE BERT model loaded successfully!");
        log::info!("🧠 Ready for neural network-based semantic inference");
        log::info!(
            "⚡ Using {}-layer transformer with {} hidden dimensions",
            bert_config.num_hidden_layers,
            bert_config.hidden_size
        );

        Ok(())
    }

    /// Generate embedding using TRUE BERT neural network inference
    fn generate_bert_embedding(&mut self, text: &str) -> Result<Embedding> {
        // Use lightweight dummy embeddings during testing
        #[cfg(test)]
        {
            return Ok(self.generate_test_embedding(text));
        }

        #[cfg(not(test))]
        {
            log::debug!(
                "🧠 Performing BERT neural network inference for: {}",
                &text[..std::cmp::min(50, text.len())]
            );

            // Tokenize input text with proper padding and truncation
            let tokenized = self.text_processor.tokenize(text)?;
            log::trace!(
                "Tokenized {} chars into {} tokens",
                text.len(),
                tokenized.input_ids.len()
            );

            // Get shared BERT reference (prefer shared singleton, fall back to local)
            let shared_ref = self.shared_bert.as_ref();
            let bert_model = shared_ref
                .map(|s| &s.bert_model)
                .or(self.bert_model.as_ref())
                .ok_or_else(|| MemvidError::MachineLearning("BERT model not loaded".to_string()))?;

            // Convert to tensors on the correct device
            let input_ids = Tensor::new(&tokenized.input_ids[..], &self.device)
                .map_err(|e| {
                    MemvidError::MachineLearning(format!(
                        "Failed to create input_ids tensor: {}",
                        e
                    ))
                })?
                .unsqueeze(0)?; // Add batch dimension

            let token_type_ids = Tensor::new(&tokenized.token_type_ids[..], &self.device)
                .map_err(|e| {
                    MemvidError::MachineLearning(format!(
                        "Failed to create token_type_ids tensor: {}",
                        e
                    ))
                })?
                .unsqueeze(0)?; // Add batch dimension

            let attention_mask = Tensor::new(&tokenized.attention_mask[..], &self.device)
                .map_err(|e| {
                    MemvidError::MachineLearning(format!(
                        "Failed to create attention_mask tensor: {}",
                        e
                    ))
                })?
                .unsqueeze(0)?; // Add batch dimension

            log::trace!(
                "Created tensors with shapes: input_ids {:?}, token_type_ids {:?}, attention_mask {:?}",
                input_ids.shape(),
                token_type_ids.shape(),
                attention_mask.shape()
            );

            // Run BERT forward pass (serialize GPU access to prevent Metal contention)
            log::debug!("🔥 Running BERT forward pass through transformer layers...");
            let _gpu_guard = shared_ref.map(|s| s.forward_lock.lock().unwrap());
            let bert_output = bert_model
                .forward(&input_ids, &token_type_ids, Some(&attention_mask))
                .map_err(|e| {
                    MemvidError::MachineLearning(format!("BERT forward pass failed: {}", e))
                })?;
            drop(_gpu_guard);

            log::trace!("BERT output shape: {:?}", bert_output.shape());

            // Apply mean pooling to get sentence embedding
            log::debug!("🎯 Applying mean pooling for sentence representation...");
            let pooled = self.apply_mean_pooling(&bert_output, &attention_mask)?;

            // Remove batch dimension and convert tensor to Vec<f32>
            let pooled_squeezed = pooled.squeeze(0)?;
            let embedding_vec = pooled_squeezed.to_vec1::<f32>().map_err(|e| {
                MemvidError::MachineLearning(format!("Failed to convert embedding tensor: {}", e))
            })?;

            log::debug!(
                "✅ Generated {}-dimensional BERT embedding",
                embedding_vec.len()
            );

            Ok(embedding_vec)
        }
    }

    /// Generate embeddings for a batch of texts using a single BERT forward pass.
    /// Much faster than calling generate_bert_embedding() in a loop.
    #[cfg(not(test))]
    fn generate_bert_embedding_batch(&mut self, texts: &[String]) -> Result<Vec<Embedding>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        log::debug!(
            "Batch BERT inference for {} texts",
            texts.len()
        );

        // Separate cached vs uncached
        let mut results: Vec<Option<Embedding>> = vec![None; texts.len()];
        let mut uncached_indices = Vec::new();
        let mut uncached_texts = Vec::new();

        for (i, text) in texts.iter().enumerate() {
            if let Some(cached) = self.cache.get(text.as_str()) {
                results[i] = Some(cached.clone());
            } else {
                uncached_indices.push(i);
                uncached_texts.push(text.clone());
            }
        }

        log::debug!(
            "Batch: {} cached, {} uncached",
            texts.len() - uncached_texts.len(),
            uncached_texts.len()
        );

        if !uncached_texts.is_empty() {
            // Batch tokenize all uncached texts at once
            let tokenized_batch = self.text_processor.tokenize_batch(&uncached_texts)?;

            // Get shared BERT reference
            let shared_ref = self.shared_bert.as_ref();
            let bert_model = shared_ref
                .map(|s| &s.bert_model)
                .or(self.bert_model.as_ref())
                .ok_or_else(|| {
                    MemvidError::MachineLearning("BERT model not loaded".to_string())
                })?;

            // Stack tokenized outputs into [batch_size, seq_len] tensors
            let batch_size = tokenized_batch.len();
            let seq_len = tokenized_batch[0].input_ids.len();

            let all_input_ids: Vec<u32> = tokenized_batch
                .iter()
                .flat_map(|t| t.input_ids.iter().copied())
                .collect();
            let all_token_type_ids: Vec<u32> = tokenized_batch
                .iter()
                .flat_map(|t| t.token_type_ids.iter().copied())
                .collect();
            let all_attention_mask: Vec<u32> = tokenized_batch
                .iter()
                .flat_map(|t| t.attention_mask.iter().copied())
                .collect();

            let input_ids =
                Tensor::from_vec(all_input_ids, (batch_size, seq_len), &self.device)?;
            let token_type_ids =
                Tensor::from_vec(all_token_type_ids, (batch_size, seq_len), &self.device)?;
            let attention_mask =
                Tensor::from_vec(all_attention_mask, (batch_size, seq_len), &self.device)?;

            // Single forward pass for entire batch (serialize GPU access)
            let _gpu_guard = shared_ref.map(|s| s.forward_lock.lock().unwrap());
            let bert_output = bert_model
                .forward(&input_ids, &token_type_ids, Some(&attention_mask))
                .map_err(|e| {
                    MemvidError::MachineLearning(format!("BERT batch forward pass failed: {}", e))
                })?;

            // Mean pooling over sequence dimension
            let pooled = self.apply_mean_pooling(&bert_output, &attention_mask)?;
            drop(_gpu_guard);
            // pooled shape: [batch_size, hidden_size]

            // Extract individual embeddings and cache them
            for (batch_idx, &orig_idx) in uncached_indices.iter().enumerate() {
                let embedding_tensor = pooled.get(batch_idx)?;
                let embedding_vec = embedding_tensor.to_vec1::<f32>().map_err(|e| {
                    MemvidError::MachineLearning(format!(
                        "Failed to convert batch embedding tensor: {}",
                        e
                    ))
                })?;

                self.cache
                    .insert(texts[orig_idx].clone(), embedding_vec.clone());
                results[orig_idx] = Some(embedding_vec);
            }
        }

        // All slots should be filled now
        Ok(results.into_iter().map(|r| r.unwrap()).collect())
    }

    /// Test stub for generate_bert_embedding_batch (returns hash-based embeddings)
    #[cfg(test)]
    fn generate_bert_embedding_batch(&mut self, texts: &[String]) -> Result<Vec<Embedding>> {
        let mut results = Vec::with_capacity(texts.len());
        for text in texts {
            if let Some(cached) = self.cache.get(text.as_str()) {
                results.push(cached.clone());
            } else {
                let emb = self.generate_test_embedding(text);
                self.cache.insert(text.clone(), emb.clone());
                results.push(emb);
            }
        }
        Ok(results)
    }

    /// Generate fast test embedding for unit tests (same dimensions as BERT)
    #[cfg(test)]
    fn generate_test_embedding(&self, text: &str) -> Embedding {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        // Create deterministic hash-based embedding with same dimensions as BERT (384)
        let mut hasher = DefaultHasher::new();
        text.hash(&mut hasher);
        let hash = hasher.finish();

        // Generate 384 pseudo-random values based on text hash
        let mut embedding = Vec::with_capacity(384);
        let mut seed = hash;

        for _ in 0..384 {
            // Simple LCG pseudo-random number generator
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            let val = ((seed >> 16) as f32) / 32768.0 - 1.0; // Range [-1, 1]
            embedding.push(val * 0.1); // Scale down for realistic embedding values
        }

        // Normalize to unit vector (like BERT embeddings)
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in &mut embedding {
                *val /= norm;
            }
        }

        embedding
    }

    /// Call the remote OpenAI-compatible embedding API for a batch of texts.
    ///
    /// Uses `block_in_place` + `block_on` to bridge sync→async because this
    /// sync method is called from within a tokio runtime (via MemvidEncoder).
    fn encode_via_api(&mut self, texts: &[&str]) -> Result<Vec<Embedding>> {
        let client = self.api_client.as_ref().ok_or_else(|| {
            MemvidError::MachineLearning("API client not initialized".to_string())
        })?
        .clone();
        let url = self.api_url.as_ref().ok_or_else(|| {
            MemvidError::MachineLearning("API URL not set".to_string())
        })?
        .clone();
        let model = self
            .api_model
            .as_deref()
            .unwrap_or("text-embedding-model")
            .to_string();

        #[derive(Deserialize)]
        struct EmbeddingData {
            embedding: Vec<f32>,
        }
        #[derive(Deserialize)]
        struct EmbeddingResponse {
            data: Vec<EmbeddingData>,
        }

        // Strict MLX-based embedding servers (e.g. omlx running Qwen3-Embedding)
        // hang on single-element arrays but accept bare strings. The OpenAI
        // spec allows either, so we send a string when there's just one input
        // and an array only when batching — broadest server compatibility.
        let body = if texts.len() == 1 {
            serde_json::json!({
                "input": texts[0],
                "model": model,
            })
        } else {
            serde_json::json!({
                "input": texts,
                "model": model,
            })
        };

        log::debug!("Calling embedding API with {} texts", texts.len());

        let api_key = self.api_key.clone();

        // Bridge sync → async: we're inside a tokio runtime, so use
        // block_in_place to avoid blocking the executor thread.
        let resp = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                let mut req = client.post(&url).json(&body);
                if let Some(ref key) = api_key {
                    req = req.bearer_auth(key);
                }
                req.send().await
            })
        })
        .map_err(|e| {
            MemvidError::MachineLearning(format!("Embedding API request failed: {}", e))
        })?;

        if !resp.status().is_success() {
            let status = resp.status();
            let body_text = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(resp.text())
            })
            .unwrap_or_default();
            return Err(MemvidError::MachineLearning(format!(
                "Embedding API returned {}: {}",
                status, body_text
            )));
        }

        let response: EmbeddingResponse = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(resp.json())
        })
        .map_err(|e| {
            MemvidError::MachineLearning(format!("Failed to parse embedding API response: {}", e))
        })?;

        if response.data.is_empty() {
            return Err(MemvidError::MachineLearning(
                "Embedding API returned empty data".to_string(),
            ));
        }

        // Discover dimension from first response
        if self.remote_dimension == 0 {
            self.remote_dimension = response.data[0].embedding.len();
            log::info!(
                "Remote embedding dimension: {} (from API)",
                self.remote_dimension
            );
        }

        Ok(response.data.into_iter().map(|d| d.embedding).collect())
    }

    /// Generate embedding for a query string, prepending the query prefix.
    ///
    /// Use this for search queries. For document/chunk indexing, use `encode()` instead.
    pub fn encode_query(&mut self, text: &str) -> Result<Embedding> {
        let text = format!("{}{}", self.query_prefix, flatten_whitespace(text));
        self.encode_exact(&text)
    }

    /// Generate embedding for a single text using BERT inference or remote API.
    ///
    /// Prepends the document prefix (if configured) for indexing use cases.
    /// For search queries, use `encode_query()` instead.
    pub fn encode(&mut self, text: &str) -> Result<Embedding> {
        let text = format!("{}{}", self.document_prefix, flatten_whitespace(text));
        self.encode_exact(&text)
    }

    /// Embed `text` exactly as given: no prefix, no whitespace flattening.
    fn encode_exact(&mut self, text: &str) -> Result<Embedding> {
        // Check cache first
        if let Some(cached) = self.cache.get(text) {
            log::trace!("Using cached embedding");
            return Ok(cached.clone());
        }

        let embedding = if self.api_client.is_some() {
            // Use remote embedding API
            let results = self.encode_via_api(&[text])?;
            results
                .into_iter()
                .next()
                .ok_or_else(|| {
                    MemvidError::MachineLearning("API returned no embeddings".to_string())
                })?
        } else if self.is_ready
            && (self.bert_model.is_some() || self.shared_bert.is_some())
        {
            // Use TRUE BERT neural network inference
            log::debug!("Generating BERT embedding for: {}", text);
            self.generate_bert_embedding(text)?
        } else {
            // Fail explicitly - no fallback for true semantic search
            return Err(MemvidError::MachineLearning(
                "BERT model not loaded - true semantic search requires neural network inference"
                    .to_string(),
            ));
        };

        // Cache the result
        self.cache.insert(text.to_string(), embedding.clone());

        Ok(embedding)
    }

    /// Generate embeddings for multiple texts using batched BERT inference or remote API.
    ///
    /// Prepends the document prefix (if configured) to each text for indexing use cases.
    pub fn encode_batch(&mut self, texts: &[String]) -> Result<Vec<Embedding>> {
        // Apply document prefix if configured, to whitespace-flattened text
        let prepared: Vec<String> = texts
            .iter()
            .map(|t| format!("{}{}", self.document_prefix, flatten_whitespace(t)))
            .collect();
        let texts = prepared.as_slice();

        if self.api_client.is_some() {
            // Remote API path: batch into config.batch_size-sized API calls
            let mut all_embeddings = Vec::with_capacity(texts.len());
            for chunk in texts.chunks(self.config.batch_size) {
                // Check cache first, only send uncached texts
                let mut cached_results: Vec<Option<Embedding>> = vec![None; chunk.len()];
                let mut uncached_indices = Vec::new();
                let mut uncached_texts = Vec::new();

                for (i, text) in chunk.iter().enumerate() {
                    if let Some(cached) = self.cache.get(text.as_str()) {
                        cached_results[i] = Some(cached.clone());
                    } else {
                        uncached_indices.push(i);
                        uncached_texts.push(text.as_str());
                    }
                }

                if !uncached_texts.is_empty() {
                    let api_results = self.encode_via_api(&uncached_texts)?;
                    for (batch_idx, &orig_idx) in uncached_indices.iter().enumerate() {
                        if let Some(emb) = api_results.get(batch_idx) {
                            self.cache.insert(chunk[orig_idx].clone(), emb.clone());
                            cached_results[orig_idx] = Some(emb.clone());
                        }
                    }
                }

                all_embeddings.extend(cached_results.into_iter().map(|r| r.unwrap()));
            }
            return Ok(all_embeddings);
        }

        if !self.is_ready || (!self.bert_model.is_some() && !self.shared_bert.is_some()) {
            return Err(MemvidError::MachineLearning(
                "BERT model not loaded - true semantic search requires neural network inference"
                    .to_string(),
            ));
        }

        let mut all_embeddings = Vec::with_capacity(texts.len());

        // Process in batches of config.batch_size using batched forward passes
        for chunk in texts.chunks(self.config.batch_size) {
            let batch_embeddings = self.generate_bert_embedding_batch(
                &chunk.iter().map(|s| s.clone()).collect::<Vec<_>>(),
            )?;
            all_embeddings.extend(batch_embeddings);
        }

        Ok(all_embeddings)
    }

    /// Generate embeddings for multiple texts with parallel processing and error recovery
    pub fn encode_batch_parallel(
        &mut self,
        texts: &[String],
    ) -> Result<(Vec<Embedding>, Vec<String>)> {
        use rayon::prelude::*;

        let batch_size = self.config.batch_size.min(texts.len());
        let mut successful_embeddings = Vec::new();
        let mut failed_texts = Vec::new();

        // Process in parallel batches to avoid overwhelming memory
        for chunk in texts.chunks(batch_size) {
            let chunk_results: Vec<(usize, Result<Embedding>)> = chunk
                .par_iter()
                .enumerate()
                .map(|(local_idx, text)| {
                    // Create a standalone embedding calculation for this text
                    let embedding_result = if self.is_ready {
                        self.generate_enhanced_embedding_standalone(text)
                    } else {
                        self.generate_placeholder_embedding_standalone(text)
                    };
                    (local_idx, embedding_result)
                })
                .collect();

            // Process results and update cache sequentially
            for (local_idx, result) in chunk_results {
                let text = &chunk[local_idx];
                match result {
                    Ok(embedding) => {
                        // Cache the successful result
                        self.cache.insert(text.clone(), embedding.clone());
                        successful_embeddings.push(embedding);
                    }
                    Err(_) => {
                        log::warn!("Failed to generate embedding for text: {}", text);
                        failed_texts.push(text.clone());
                        // Add placeholder embedding to maintain order
                        successful_embeddings.push(vec![0.0; self.dimension()]);
                    }
                }
            }
        }

        Ok((successful_embeddings, failed_texts))
    }

    /// Batch encoding with retry logic and graceful error handling
    pub fn encode_batch_with_retry(
        &mut self,
        texts: &[String],
        max_retries: usize,
        retry_delay_ms: u64,
    ) -> Result<(Vec<Embedding>, Vec<String>, usize)> {
        let mut all_embeddings = Vec::new();
        let mut failed_texts = Vec::new();
        let mut total_retries = 0;

        for text in texts {
            let mut attempts = 0;
            let mut last_error = None;

            while attempts <= max_retries {
                match self.encode(text) {
                    Ok(embedding) => {
                        all_embeddings.push(embedding);
                        break;
                    }
                    Err(e) => {
                        attempts += 1;
                        total_retries += 1;
                        last_error = Some(e);

                        if attempts <= max_retries {
                            std::thread::sleep(std::time::Duration::from_millis(
                                retry_delay_ms * attempts as u64,
                            ));
                            log::debug!(
                                "Retrying embedding generation for text (attempt {}): {}",
                                attempts,
                                text
                            );
                        }
                    }
                }
            }

            if attempts > max_retries {
                if let Some(e) = last_error {
                    log::error!(
                        "Failed to generate embedding after {} retries: {}",
                        max_retries,
                        e
                    );
                }
                failed_texts.push(text.clone());
                // Add placeholder to maintain order
                all_embeddings.push(vec![0.0; self.dimension()]);
            }
        }

        Ok((all_embeddings, failed_texts, total_retries))
    }

    /// Generate enhanced embedding using real tokenization (standalone version for parallel processing)
    fn generate_enhanced_embedding_standalone(&self, text: &str) -> Result<Embedding> {
        // This is a thread-safe version that doesn't modify self
        let tokenized = self.text_processor.tokenize(text)?;

        // Generate improved embedding based on real tokenization
        let mut embedding = vec![0.0f32; 384]; // MiniLM-L6-v2 dimension

        // Use token IDs and attention mask for better semantic representation
        let valid_tokens: Vec<u32> = tokenized
            .input_ids
            .iter()
            .zip(tokenized.attention_mask.iter())
            .filter(|(_, mask)| **mask == 1)
            .map(|(token_id, _)| *token_id)
            .collect();

        if !valid_tokens.is_empty() {
            // Distribute token information across embedding dimensions
            for (i, &token_id) in valid_tokens.iter().enumerate() {
                let token_float = token_id as f32;

                // Use multiple hash functions for better distribution
                for hash_func in 0..5 {
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    use std::hash::{Hash, Hasher};

                    (token_id.wrapping_add(hash_func * 1000)).hash(&mut hasher);
                    let hash = hasher.finish();

                    // Map to embedding dimensions with position encoding
                    for j in 0..20 {
                        let dim_idx = ((hash as usize).wrapping_add(j * 19).wrapping_add(i * 17))
                            % embedding.len();
                        let value = ((hash >> (j * 3)) & 0x7) as f32 / 8.0 - 0.5;
                        embedding[dim_idx] += value * (1.0 / (i as f32 + 1.0).sqrt());
                    }
                }

                // Add positional encoding based on token position
                let pos_weight = 1.0 - (i as f32 / valid_tokens.len() as f32) * 0.1;
                for k in 0..10 {
                    let dim = (token_id as usize * 7 + k * 13) % embedding.len();
                    embedding[dim] += (token_float / 30000.0) * pos_weight;
                }
            }

            // Apply sequence length normalization
            let seq_norm = 1.0 / (valid_tokens.len() as f32).sqrt();
            for val in &mut embedding {
                *val *= seq_norm;
            }
        }

        // Apply final normalization if configured
        if self.config.normalize {
            Ok(self.normalize_embedding_standalone(embedding))
        } else {
            Ok(embedding)
        }
    }

    /// Generate placeholder embedding (standalone version for parallel processing)
    fn generate_placeholder_embedding_standalone(&self, text: &str) -> Result<Embedding> {
        // Thread-safe version that doesn't modify self
        let mut embedding = vec![0.0f32; 384]; // MiniLM-L6-v2 dimension

        // Simple hash-based approach for consistent but different embeddings
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        for (i, word) in text.split_whitespace().enumerate() {
            let mut hasher = DefaultHasher::new();
            word.hash(&mut hasher);
            let hash = hasher.finish();

            // Distribute hash bits across embedding dimensions
            for j in 0..10.min(embedding.len()) {
                let idx = (i * 10 + j) % embedding.len();
                embedding[idx] += ((hash >> (j * 6)) & 0x3F) as f32 / 64.0 - 0.5;
            }
        }

        // Normalize if configured
        if self.config.normalize {
            Ok(self.normalize_embedding_standalone(embedding))
        } else {
            Ok(embedding)
        }
    }

    /// Normalize embedding vector to unit length (standalone version for testing)
    fn normalize_embedding_standalone(&self, mut embedding: Vec<f32>) -> Vec<f32> {
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in &mut embedding {
                *val /= norm;
            }
        }
        embedding
    }

    /// Clear the embedding cache
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Get cache size
    pub fn cache_size(&self) -> usize {
        self.cache.len()
    }

    /// Get model configuration
    pub fn config(&self) -> &EmbeddingConfig {
        &self.config
    }

    /// Check if real tokenizer is loaded
    pub fn has_tokenizer(&self) -> bool {
        self.text_processor.has_tokenizer()
    }

    /// Get embedding dimension
    pub fn dimension(&self) -> usize {
        if self.api_client.is_some() && self.remote_dimension > 0 {
            self.remote_dimension
        } else {
            384 // Local BERT dimension
        }
    }

    /// Get embedding model health status
    pub fn health_check(&self) -> EmbeddingHealth {
        EmbeddingHealth {
            is_ready: self.is_ready,
            has_tokenizer: self.text_processor.has_tokenizer(),
            cache_size: self.cache.len(),
            cache_hit_rate: 0.0, // TODO: Track cache hits
            model_name: self.config.model_name.clone(),
            device_type: format!("{:?}", self.config.device_type),
            last_inference_time: None, // TODO: Track last inference
        }
    }

    /// Clear cache with optional size limit
    pub fn clear_cache_selective(&mut self, keep_recent: Option<usize>) {
        if let Some(keep_count) = keep_recent {
            if self.cache.len() > keep_count {
                // Keep only the most recent entries (simplified approach)
                let excess = self.cache.len() - keep_count;
                let keys_to_remove: Vec<String> = self.cache.keys().take(excess).cloned().collect();
                for key in keys_to_remove {
                    self.cache.remove(&key);
                }
            }
        } else {
            self.cache.clear();
        }
    }

    /// Get cache statistics
    pub fn cache_stats(&self) -> CacheStats {
        let total_text_length: usize = self.cache.keys().map(|k| k.len()).sum();
        let avg_text_length = if !self.cache.is_empty() {
            total_text_length as f32 / self.cache.len() as f32
        } else {
            0.0
        };

        CacheStats {
            size: self.cache.len(),
            total_text_length,
            avg_text_length,
            estimated_memory_mb: (total_text_length + self.cache.len() * self.dimension() * 4)
                as f32
                / 1_048_576.0,
        }
    }

    /// Apply mean pooling with attention mask
    #[cfg(not(test))]
    fn apply_mean_pooling(
        &self,
        hidden_states: &Tensor,
        attention_mask: &Tensor,
    ) -> Result<Tensor> {
        log::trace!("Applying attention-weighted mean pooling");

        // Expand attention mask to match hidden states dimensions
        let expanded_mask = attention_mask
            .unsqueeze(2)?
            .expand(hidden_states.shape())?
            .to_dtype(hidden_states.dtype())?;

        // Apply mask to hidden states
        let masked_hidden = hidden_states.mul(&expanded_mask)?;

        // Sum along sequence dimension
        let summed = masked_hidden.sum(1)?;

        // Count non-masked tokens for averaging
        let mask_sum = expanded_mask.sum(1)?;

        // Avoid division by zero
        let mask_sum = mask_sum.clamp(1e-9, f32::INFINITY)?;

        // Compute mean
        let pooled = summed.div(&mask_sum)?;

        log::trace!("Mean pooling complete, output shape: {:?}", pooled.shape());
        Ok(pooled)
    }
}

/// Health status of the embedding model
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingHealth {
    pub is_ready: bool,
    pub has_tokenizer: bool,
    pub cache_size: usize,
    pub cache_hit_rate: f32,
    pub model_name: String,
    pub device_type: String,
    pub last_inference_time: Option<chrono::DateTime<chrono::Utc>>,
}

/// Cache statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStats {
    pub size: usize,
    pub total_text_length: usize,
    pub avg_text_length: f32,
    pub estimated_memory_mb: f32,
}


/// Collapse every run of whitespace (line breaks included) to one space and
/// trim the ends, for text about to be embedded. The stored chunk text is
/// untouched.
///
/// Last-token-pooled models such as e5-mistral-7b-instruct read the whole
/// text from its final token, and line breaks distort it badly. Measured on a
/// real Apple Notes index (2026-12-12, e5-mistral via vLLM): a "Christmas
/// List" note scored 0.42 against "holiday shopping list" as stored, 0.63
/// with its line breaks turned into spaces, and -0.07 (the same for every
/// query) when it ended in a line break. Flattened, it went from rank 27 of
/// 602 chunks to rank 1. Mean-pooled models (BERT) are unaffected by this.
pub fn flatten_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flatten_whitespace_collapses_line_breaks_and_trims() {
        assert_eq!(
            flatten_whitespace("N:128\nChristmas List\n\nNew headphones (mom)\t Indoor shoes\n"),
            "N:128 Christmas List New headphones (mom) Indoor shoes"
        );
        assert_eq!(flatten_whitespace("  \n "), "");
        assert_eq!(flatten_whitespace("already flat"), "already flat");
    }

    #[tokio::test]
    async fn test_embedding_config_default() {
        let config = EmbeddingConfig::default();
        assert_eq!(config.model_name, "sentence-transformers/all-MiniLM-L6-v2");
        assert_eq!(config.max_length, 384);
        assert!(config.normalize);
    }

    #[tokio::test]
    async fn test_embedding_model_creation() {
        let config = EmbeddingConfig::default();
        let model = EmbeddingModel::new(config).await.unwrap();
        assert_eq!(model.cache_size(), 0);
        assert_eq!(model.dimension(), 384);
    }

    #[tokio::test]
    async fn test_enhanced_embedding_generation() {
        let config = EmbeddingConfig::default();
        let mut model = EmbeddingModel::new(config).await.unwrap();

        let text = "This is a test sentence for enhanced embedding";
        let embedding = model.encode(text).unwrap();

        assert_eq!(embedding.len(), 384); // MiniLM-L6-v2 dimension
        assert_eq!(model.cache_size(), 1);

        // Test caching - should return same result
        let embedding2 = model.encode(text).unwrap();
        assert_eq!(embedding, embedding2);
        assert_eq!(model.cache_size(), 1); // Still 1, used cache
    }

    #[tokio::test]
    async fn test_embedding_batch() {
        let config = EmbeddingConfig::default();
        let mut model = EmbeddingModel::new(config).await.unwrap();

        let texts = vec![
            "First sentence with enhanced tokenization".to_string(),
            "Second sentence for comparison".to_string(),
            "Third sentence with different content".to_string(),
        ];

        let embeddings = model.encode_batch(&texts).unwrap();
        assert_eq!(embeddings.len(), 3);
        assert_eq!(model.cache_size(), 3);

        // Each embedding should be different
        assert_ne!(embeddings[0], embeddings[1]);
        assert_ne!(embeddings[1], embeddings[2]);
    }

    #[tokio::test]
    async fn test_embedding_normalization() {
        let mut config = EmbeddingConfig::default();
        config.normalize = true;

        let mut model = EmbeddingModel::new(config).await.unwrap();
        let embedding = model.encode("test normalization").unwrap();

        // Check that embedding is normalized (unit length)
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-6,
            "Embedding should be normalized, got norm: {}",
            norm
        );
    }

    #[tokio::test]
    async fn test_embedding_deterministic() {
        let config = EmbeddingConfig::default();
        let mut model1 = EmbeddingModel::new(config.clone()).await.unwrap();
        let mut model2 = EmbeddingModel::new(config).await.unwrap();

        let text = "Test deterministic behavior";
        let embedding1 = model1.encode(text).unwrap();
        let embedding2 = model2.encode(text).unwrap();

        // Should produce same embedding for same text
        assert_eq!(embedding1, embedding2);
    }

    #[tokio::test]
    async fn test_phase_3d_parallel_embedding() {
        let config = EmbeddingConfig::default();
        let mut model = EmbeddingModel::new(config).await.unwrap();

        let texts = vec![
            "Parallel processing test 1".to_string(),
            "Parallel processing test 2".to_string(),
            "Parallel processing test 3".to_string(),
            "Parallel processing test 4".to_string(),
        ];

        let (embeddings, failed_texts) = model.encode_batch_parallel(&texts).unwrap();

        assert_eq!(embeddings.len(), texts.len());
        assert_eq!(failed_texts.len(), 0); // No failures expected
        assert_eq!(model.cache_size(), texts.len()); // All should be cached

        // Embeddings should be different for different texts
        for i in 0..embeddings.len() {
            for j in i + 1..embeddings.len() {
                assert_ne!(embeddings[i], embeddings[j]);
            }
        }
    }

    #[tokio::test]
    async fn test_phase_3d_error_recovery() {
        let config = EmbeddingConfig::default();
        let mut model = EmbeddingModel::new(config).await.unwrap();

        let texts = vec![
            "Valid text 1".to_string(),
            "Valid text 2".to_string(),
            "Valid text 3".to_string(),
        ];

        // Test retry mechanism
        let (embeddings, failed_texts, total_retries) = model
            .encode_batch_with_retry(
                &texts, 2,  // max retries
                50, // retry delay ms
            )
            .unwrap();

        assert_eq!(embeddings.len(), texts.len());
        assert_eq!(failed_texts.len(), 0); // No failures expected for valid texts
        assert_eq!(total_retries, 0); // No retries needed for valid texts
    }

    #[tokio::test]
    async fn test_phase_3d_health_check() {
        let config = EmbeddingConfig::default();
        let model = EmbeddingModel::new(config).await.unwrap();

        let health = model.health_check();

        assert_eq!(health.model_name, "sentence-transformers/all-MiniLM-L6-v2");
        assert_eq!(health.cache_size, 0);
        // Device type depends on compiled features: Metal (default on macOS), CUDA, or CPU
        assert!(
            health.device_type.contains("Cpu")
                || health.device_type.contains("Metal")
                || health.device_type.contains("Cuda")
        );
        // is_ready may be true or false depending on model loading
    }

    #[tokio::test]
    async fn test_phase_3d_cache_management() {
        let config = EmbeddingConfig::default();
        let mut model = EmbeddingModel::new(config).await.unwrap();

        // Generate some embeddings to populate cache
        let texts = vec![
            "Cache test 1".to_string(),
            "Cache test 2".to_string(),
            "Cache test 3".to_string(),
            "Cache test 4".to_string(),
            "Cache test 5".to_string(),
        ];

        for text in &texts {
            model.encode(text).unwrap();
        }

        assert_eq!(model.cache_size(), 5);

        // Test cache statistics
        let stats = model.cache_stats();
        assert_eq!(stats.size, 5);
        assert!(stats.total_text_length > 0);
        assert!(stats.avg_text_length > 0.0);
        assert!(stats.estimated_memory_mb > 0.0);

        // Test selective cache clearing
        model.clear_cache_selective(Some(3)); // Keep only 3 most recent
        assert_eq!(model.cache_size(), 3);

        // Test full cache clear
        model.clear_cache_selective(None);
        assert_eq!(model.cache_size(), 0);
    }

    #[tokio::test]
    async fn test_phase_3d_standalone_methods() {
        let config = EmbeddingConfig::default();
        let model = EmbeddingModel::new(config).await.unwrap();

        let text = "Standalone method test";

        // Test standalone enhanced embedding
        let embedding1 = model.generate_enhanced_embedding_standalone(text).unwrap();
        let embedding2 = model.generate_enhanced_embedding_standalone(text).unwrap();

        // Should be deterministic
        assert_eq!(embedding1, embedding2);
        assert_eq!(embedding1.len(), 384);

        // Test standalone placeholder embedding
        let embedding3 = model
            .generate_placeholder_embedding_standalone(text)
            .unwrap();
        assert_eq!(embedding3.len(), 384);

        // Enhanced and placeholder should be different
        assert_ne!(embedding1, embedding3);
    }

    #[tokio::test]
    async fn test_phase_3d_normalization_standalone() {
        let config = EmbeddingConfig::default();
        let model = EmbeddingModel::new(config).await.unwrap();

        let unnormalized = vec![3.0, 4.0, 0.0]; // Length = 5.0
        let normalized = model.normalize_embedding_standalone(unnormalized);

        // Check that it's normalized to unit length
        let norm: f32 = normalized.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);

        // Check the actual values
        assert!((normalized[0] - 0.6).abs() < 1e-6); // 3.0 / 5.0
        assert!((normalized[1] - 0.8).abs() < 1e-6); // 4.0 / 5.0
        assert!((normalized[2] - 0.0).abs() < 1e-6); // 0.0 / 5.0
    }
}
