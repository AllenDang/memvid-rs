//! Model management for memvid-rs ML system
//!
//! This module handles downloading, caching, and managing ML models
//! using pure Rust implementations.

use crate::error::{MemvidError, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Types of models supported
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum ModelType {
    /// Sentence transformer for embeddings
    SentenceTransformer,
    /// BERT-based models
    Bert,
    /// Custom models
    Custom(String),
}

/// Model metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Model name/identifier
    pub name: String,
    /// Model type
    pub model_type: ModelType,
    /// Local path to model files
    pub local_path: Option<PathBuf>,
    /// HuggingFace model hub identifier
    pub hub_id: Option<String>,
    /// Model configuration
    pub config: ModelConfig,
}

/// Model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Model dimension
    pub dimension: usize,
    /// Maximum sequence length
    pub max_length: usize,
    /// Whether model is cached locally
    pub cached: bool,
    /// Additional parameters
    pub params: HashMap<String, String>,
}

/// Model manager for downloading and caching models
pub struct ModelManager {
    /// Cache directory for models
    cache_dir: PathBuf,
    /// Available models
    models: HashMap<String, ModelInfo>,
}

impl ModelManager {
    /// Create new model manager
    pub fn new(cache_dir: Option<PathBuf>) -> Result<Self> {
        let cache_dir = cache_dir.unwrap_or_else(|| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
            PathBuf::from(home)
                .join(".cache")
                .join("memvid-rs")
                .join("models")
        });

        // Create cache directory if it doesn't exist
        std::fs::create_dir_all(&cache_dir)?;

        let mut manager = Self {
            cache_dir,
            models: HashMap::new(),
        };

        // Register default models
        manager.register_default_models()?;

        Ok(manager)
    }

    /// Resolve hf-hub cache snapshot directory for a model.
    /// hf-hub stores models at ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<hash>/
    fn resolve_hf_hub_cache(hub_id: &str) -> Option<PathBuf> {
        let hf_home = std::env::var("HF_HOME")
            .unwrap_or_else(|_| {
                let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
                format!("{}/.cache/huggingface", home)
            });
        let safe_name = hub_id.replace('/', "--");
        let model_dir = PathBuf::from(hf_home).join("hub").join(format!("models--{}", safe_name));
        let snapshots_dir = model_dir.join("snapshots");
        // Return the first (usually only) snapshot directory
        if let Ok(entries) = std::fs::read_dir(&snapshots_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    // Verify it has at least config.json
                    if path.join("config.json").exists() {
                        log::debug!("Found hf-hub cached model at {:?}", path);
                        return Some(path);
                    }
                }
            }
        }
        None
    }

    /// Register default models
    fn register_default_models(&mut self) -> Result<()> {
        // Pre-check if models already exist on disk to avoid unnecessary hf_hub API calls.
        // Check: (1) memvid-rs cache, (2) hf-hub cache (from psyxe-mcp warmup or other tools)
        let mini_lm_full_dir = self
            .cache_dir
            .join("sentence-transformers/all-MiniLM-L6-v2");
        let mini_lm_short_dir = self.cache_dir.join("all-MiniLM-L6-v2");
        let (mini_lm_cached, mini_lm_dir) =
            if Self::validate_model_files_static(&mini_lm_full_dir).unwrap_or(false) {
                (true, Some(mini_lm_full_dir))
            } else if Self::validate_model_files_static(&mini_lm_short_dir).unwrap_or(false) {
                (true, Some(mini_lm_short_dir))
            } else if let Some(hf_dir) = Self::resolve_hf_hub_cache("sentence-transformers/all-MiniLM-L6-v2") {
                // Found in hf-hub cache (downloaded by warmup or another tool)
                log::info!("Using hf-hub cached model at {:?}", hf_dir);
                (true, Some(hf_dir))
            } else {
                (false, None)
            };

        if mini_lm_cached {
            log::debug!(
                "all-MiniLM-L6-v2 pre-cached at {:?}",
                mini_lm_dir.as_ref().unwrap()
            );
        }

        let mini_lm = ModelInfo {
            name: "all-MiniLM-L6-v2".to_string(),
            model_type: ModelType::SentenceTransformer,
            local_path: mini_lm_dir,
            hub_id: Some("sentence-transformers/all-MiniLM-L6-v2".to_string()),
            config: ModelConfig {
                dimension: 384,
                max_length: 384,
                cached: mini_lm_cached,
                params: HashMap::new(),
            },
        };

        // Register with both short and full names for compatibility
        self.models
            .insert("all-MiniLM-L6-v2".to_string(), mini_lm.clone());
        self.models.insert(
            "sentence-transformers/all-MiniLM-L6-v2".to_string(),
            mini_lm,
        );

        // Register BGE-small-en-v1.5 (retrieval-optimized, same 384 dims)
        let bge_small_full_dir = self.cache_dir.join("BAAI/bge-small-en-v1.5");
        let bge_small_short_dir = self.cache_dir.join("bge-small-en-v1.5");
        let (bge_small_cached, bge_small_dir) =
            if Self::validate_model_files_static(&bge_small_full_dir).unwrap_or(false) {
                (true, Some(bge_small_full_dir))
            } else if Self::validate_model_files_static(&bge_small_short_dir).unwrap_or(false) {
                (true, Some(bge_small_short_dir))
            } else if let Some(hf_dir) = Self::resolve_hf_hub_cache("BAAI/bge-small-en-v1.5") {
                (true, Some(hf_dir))
            } else {
                (false, None)
            };

        let bge_small = ModelInfo {
            name: "bge-small-en-v1.5".to_string(),
            model_type: ModelType::SentenceTransformer,
            local_path: bge_small_dir,
            hub_id: Some("BAAI/bge-small-en-v1.5".to_string()),
            config: ModelConfig {
                dimension: 384,
                max_length: 512,
                cached: bge_small_cached,
                params: HashMap::new(),
            },
        };

        self.models
            .insert("bge-small-en-v1.5".to_string(), bge_small.clone());
        self.models
            .insert("BAAI/bge-small-en-v1.5".to_string(), bge_small);

        // Register other common models
        let bert_dir = self.cache_dir.join("bert-base-uncased");
        let bert_cached = Self::validate_model_files_static(&bert_dir).unwrap_or(false);

        let bert_base = ModelInfo {
            name: "bert-base-uncased".to_string(),
            model_type: ModelType::Bert,
            local_path: if bert_cached { Some(bert_dir) } else { None },
            hub_id: Some("bert-base-uncased".to_string()),
            config: ModelConfig {
                dimension: 768,
                max_length: 512,
                cached: bert_cached,
                params: HashMap::new(),
            },
        };

        self.models
            .insert("bert-base-uncased".to_string(), bert_base);

        Ok(())
    }

    /// Get model info by name
    pub fn get_model(&self, name: &str) -> Option<&ModelInfo> {
        self.models.get(name)
    }

    /// List available models
    pub fn list_models(&self) -> Vec<&ModelInfo> {
        self.models.values().collect()
    }

    /// Check if model is cached locally
    pub fn is_cached(&self, name: &str) -> bool {
        if let Some(model) = self.models.get(name) {
            model.config.cached && model.local_path.is_some()
        } else {
            false
        }
    }

    /// Get cache directory
    pub fn cache_dir(&self) -> &PathBuf {
        &self.cache_dir
    }

    /// Download and cache model from HuggingFace Hub
    pub async fn download_model(&mut self, name: &str) -> Result<PathBuf> {
        let model = self
            .models
            .get_mut(name)
            .ok_or_else(|| MemvidError::MachineLearning(format!("Model '{}' not found", name)))?;

        if let Some(local_path) = &model.local_path {
            if local_path.exists() && Self::validate_model_files_static(local_path)? {
                log::info!("Model '{}' already cached at {:?}", name, local_path);
                return Ok(local_path.clone());
            }
        }

        // Check hf-hub cache before downloading (model may have been cached by warmup)
        if let Some(hub_id) = &model.hub_id {
            if let Some(hf_dir) = Self::resolve_hf_hub_cache(hub_id) {
                log::info!("Model '{}' found in hf-hub cache at {:?}", name, hf_dir);
                model.local_path = Some(hf_dir.clone());
                model.config.cached = true;
                return Ok(hf_dir);
            }
        }

        let model_dir = self.cache_dir.join(name);
        std::fs::create_dir_all(&model_dir)?;

        if let Some(hub_id) = &model.hub_id {
            log::info!(
                "Downloading model '{}' from HuggingFace Hub: {}",
                name,
                hub_id
            );

            // Download essential model files
            let files_to_download = vec![
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
                "vocab.txt", // For BERT-based models
            ];

            let mut downloaded_any = false;
            for file_name in files_to_download {
                match Self::download_file_static(hub_id, file_name, &model_dir) {
                    Ok(_) => {
                        downloaded_any = true;
                        log::debug!("Downloaded {}/{}", hub_id, file_name);
                    }
                    Err(e) => {
                        // Some files are optional, only warn
                        log::warn!("Failed to download {}/{}: {}", hub_id, file_name, e);
                    }
                }
            }

            if downloaded_any {
                log::info!("Successfully downloaded model files for '{}'", name);
                model.local_path = Some(model_dir.clone());
                model.config.cached = true;
            } else {
                log::error!("Failed to download any files for model '{}'", name);
                return Err(MemvidError::MachineLearning(format!(
                    "Failed to download model '{}'",
                    name
                )));
            }
        } else {
            // Create placeholder for models without hub_id
            log::warn!(
                "No HuggingFace Hub ID for model '{}', creating placeholder",
                name
            );
            model.local_path = Some(model_dir.clone());
            model.config.cached = true;
        }

        Ok(model_dir)
    }

    /// Download a single file from HuggingFace Hub (static method to avoid borrowing issues)
    fn download_file_static(repo_id: &str, filename: &str, target_dir: &Path) -> Result<()> {
        let target_path = target_dir.join(filename);

        // Skip if file already exists and is valid
        if target_path.exists() && target_path.metadata()?.len() > 0 {
            return Ok(());
        }

        // Try hf-hub API first
        match Self::download_via_hf_hub(repo_id, filename, &target_path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                log::debug!("hf-hub download failed for {}: {}, trying direct HTTP", filename, e);
            }
        }

        // Fallback: direct HTTP download from HuggingFace via curl
        let url = format!("https://huggingface.co/{}/resolve/main/{}", repo_id, filename);
        log::info!("Downloading {} via curl", url);
        let output = std::process::Command::new("curl")
            .args(["-sL", "-o", &target_path.to_string_lossy(), &url])
            .output()
            .map_err(|e| MemvidError::MachineLearning(format!("Failed to run curl: {}", e)))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(MemvidError::MachineLearning(format!(
                "curl failed for {}: {}",
                filename, stderr
            )));
        }

        // Verify file was actually written
        if !target_path.exists() || target_path.metadata().map(|m| m.len()).unwrap_or(0) == 0 {
            return Err(MemvidError::MachineLearning(format!(
                "Downloaded file is empty: {}",
                filename
            )));
        }

        log::info!("Downloaded {} to {:?}", filename, target_path);
        Ok(())
    }

    /// Try downloading via hf-hub crate API
    fn download_via_hf_hub(repo_id: &str, filename: &str, target_path: &Path) -> Result<()> {
        use hf_hub::api::sync::Api;

        let api = Api::new()
            .map_err(|e| MemvidError::MachineLearning(format!("Failed to create HF API: {}", e)))?;

        let repo = api.model(repo_id.to_string());
        let downloaded_path = repo.get(filename).map_err(|e| {
            MemvidError::MachineLearning(format!("hf-hub get failed: {}", e))
        })?;

        std::fs::copy(&downloaded_path, target_path).map_err(|e| {
            MemvidError::MachineLearning(format!("Failed to copy file: {}", e))
        })?;

        Ok(())
    }

    /// Validate that essential model files exist (static method)
    fn validate_model_files_static(model_dir: &Path) -> Result<bool> {
        let essential_files = vec!["config.json"];

        for file_name in essential_files {
            let file_path = model_dir.join(file_name);
            if !file_path.exists() || file_path.metadata()?.len() == 0 {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// Add custom model
    pub fn add_model(&mut self, model_info: ModelInfo) {
        self.models.insert(model_info.name.clone(), model_info);
    }

    /// Remove model from cache
    pub fn remove_model(&mut self, name: &str) -> Result<()> {
        if let Some(model) = self.models.get_mut(name) {
            if let Some(local_path) = &model.local_path {
                if local_path.exists() {
                    std::fs::remove_dir_all(local_path)?;
                }
            }
            model.local_path = None;
            model.config.cached = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn test_model_manager_creation() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(Some(temp_dir.path().to_path_buf())).unwrap();

        assert!(manager.cache_dir().exists());
        assert!(manager.get_model("all-MiniLM-L6-v2").is_some());
        assert!(manager.get_model("bert-base-uncased").is_some());
    }

    #[tokio::test]
    async fn test_model_listing() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(Some(temp_dir.path().to_path_buf())).unwrap();

        let models = manager.list_models();
        assert!(models.len() >= 2); // at least our default models

        let model_names: Vec<&str> = models.iter().map(|m| m.name.as_str()).collect();
        assert!(model_names.contains(&"all-MiniLM-L6-v2"));
        assert!(model_names.contains(&"bert-base-uncased"));
    }

    #[tokio::test]
    async fn test_model_caching() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = ModelManager::new(Some(temp_dir.path().to_path_buf())).unwrap();

        // A fresh manager only reports the model as cached when it finds an
        // existing HuggingFace download on this machine.
        assert_eq!(
            manager.is_cached("all-MiniLM-L6-v2"),
            ModelManager::resolve_hf_hub_cache("sentence-transformers/all-MiniLM-L6-v2").is_some()
        );

        let model_path = manager.download_model("all-MiniLM-L6-v2").await.unwrap();
        assert!(model_path.exists());
        assert!(manager.is_cached("all-MiniLM-L6-v2"));
    }
}
