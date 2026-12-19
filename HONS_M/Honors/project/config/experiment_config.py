"""
Experiment configuration management.
Loads and validates configuration from YAML file.
"""

import logging
import yaml
from pathlib import Path
from typing import Dict, Any, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExperimentConfig:
    """Configuration manager for experiments."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self._validate_config()
        
        logger.info(f"Configuration loaded from {config_path}")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            logger.warning(f"Config file not found: {self.config_path}. Using defaults.")
            return self._get_default_config()
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        return config
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'dataset': {
                'name': 'edge-iiotset',
                'path': 'data/raw/',
                'num_clients': 10,
                'split_ratio': 0.8,
                'non_iid': True
            },
            'model': {
                'type': 'random_forest',
                'n_estimators': 100,
                'max_depth': 20,
                'random_state': 42
            },
            'federated': {
                'num_rounds': 50,
                'min_clients': 5,
                'fraction_fit': 1.0,
                'fraction_evaluate': 1.0
            },
            'privacy': {
                'use_differential_privacy': True,
                'epsilon': 1.0,
                'delta': 1e-5
            },
            'experiment': {
                'output_dir': 'results/',
                'log_dir': 'logs/',
                'save_frequency': 10,
                'seed': 42
            }
        }
    
    def _validate_config(self) -> None:
        """Validate configuration parameters."""
        # Validate dataset config
        assert self.config['dataset']['num_clients'] > 0, "num_clients must be positive"
        assert 0 < self.config['dataset']['split_ratio'] < 1, "split_ratio must be in (0, 1)"
        
        # Validate model config
        assert self.config['model']['n_estimators'] > 0, "n_estimators must be positive"
        
        # Validate federated config
        assert self.config['federated']['num_rounds'] > 0, "num_rounds must be positive"
        assert self.config['federated']['min_clients'] > 0, "min_clients must be positive"
        
        # Validate privacy config
        if self.config['privacy']['use_differential_privacy']:
            assert self.config['privacy']['epsilon'] > 0, "epsilon must be positive"
            assert self.config['privacy']['delta'] > 0, "delta must be positive"
        
        logger.info("Configuration validated successfully")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports nested keys with '.')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value.
        
        Args:
            key: Configuration key (supports nested keys with '.')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        logger.info(f"Set {key} = {value}")
    
    def save(self, output_path: Optional[str] = None) -> None:
        """
        Save configuration to YAML file.
        
        Args:
            output_path: Output path (uses original path if None)
        """
        if output_path is None:
            output_path = self.config_path
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
        
        logger.info(f"Configuration saved to {output_path}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return self.config.copy()
    
    def __getitem__(self, key: str) -> Any:
        """Allow dict-style access."""
        return self.get(key)
    
    def __setitem__(self, key: str, value: Any) -> None:
        """Allow dict-style setting."""
        self.set(key, value)
    
    def __str__(self) -> str:
        """String representation."""
        return yaml.dump(self.config, default_flow_style=False, sort_keys=False)


def main():
    """Test configuration management."""
    logger.info("="*60)
    logger.info("Testing Configuration Management")
    logger.info("="*60)
    
    # Load configuration
    logger.info("\n1. Loading configuration...")
    config = ExperimentConfig("config/config.yaml")
    
    # Print configuration
    logger.info("\n2. Current configuration:")
    print(config)
    
    # Get values
    logger.info("\n3. Getting configuration values...")
    logger.info(f"Dataset name: {config.get('dataset.name')}")
    logger.info(f"Number of clients: {config.get('dataset.num_clients')}")
    logger.info(f"Privacy epsilon: {config.get('privacy.epsilon')}")
    logger.info(f"Federated rounds: {config.get('federated.num_rounds')}")
    
    # Set values
    logger.info("\n4. Modifying configuration...")
    config.set('federated.num_rounds', 100)
    config.set('privacy.epsilon', 0.5)
    logger.info(f"Updated rounds: {config.get('federated.num_rounds')}")
    logger.info(f"Updated epsilon: {config.get('privacy.epsilon')}")
    
    # Save modified configuration
    logger.info("\n5. Saving configuration...")
    config.save("config/config_modified.yaml")
    
    # Test dict-style access
    logger.info("\n6. Testing dict-style access...")
    logger.info(f"config['model.type'] = {config['model.type']}")
    config['model.n_estimators'] = 150
    logger.info(f"Updated estimators: {config['model.n_estimators']}")
    
    logger.info("\n" + "="*60)
    logger.info("Configuration Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
