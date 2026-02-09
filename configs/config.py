# -*- coding: utf-8 -*-


"""
Configuration parameters for the data preprocessing pipeline.
"""

# Data file path will be constructed from input_dir in main.py
FILE_NAME = 'pcb_dataset_final.tsv.zip'

# Feature columns to extract from the dataset
FEATURES_COLUMNS = [
    'timestamp', 'uid', 'campaign', 'conversion', 'conversion_timestamp',
    'conversion_id', 'attribution', 'click', 'click_pos', 'click_nb', 'cost',
    'cpo', 'cat1', 'cat2', 'cat3', 'cat4', 'cat5', 'cat6', 'cat7', 'cat8', 'cat9'
]

# Algorithm parameters
SCORE_ALG_POSITIVE_WEIGHT = 1.0      # Weight for positive conversions in score algorithm
SCORE_ALG_NEGATIVE_WEIGHT = 0.1      # Weight for negative conversions in score algorithm
SCORE_ALG_TOP_N = 15                 # Number of top campaigns to select in score algorithm
LONGSEQ_ALG_TOP_N = 150              # Number of top campaigns to select in longseq algorithm
RANDOM_ALG_SELECT_N = 12             # Number of campaigns to randomly select

# Data filtering parameters
MIN_SEQUENCE_LENGTH = 2              # Minimum sequence length for filtering
SAMPLE_SIZE = 10000                  # Number of rows to sample (for testing purposes)



"""
Configuration file for Counterfactual Attribution Model
Contains all hyperparameters and model settings
"""

# Model architecture parameters
MODEL_CONFIG = {
    'max_sequence_length': 16,
    'num_users': 1000000000,
    'd_model': 4,
    'uid_embedding_dim': 16,
    'num_hash_buckets': 1000000
}

# Training hyperparameters
TRAINING_CONFIG = {
    'adversarial_weight': 0.0000001,
    'contrastive_weight': 0.0000000001,
    'reg_weight': 100,
    'dml_weight': 1000,
    'learning_rate': 0.001,
    'batch_size': 512,
    'num_epochs': 100,
    'l2_regularization': 0.01,
    'clip_value_min': 0.1,
    'clip_value_max': 10.0,
    'contrastive_weight_coef': 0.1
}

# Data processing parameters
DATA_CONFIG = {
    'padding_value': 0,
    'positional_encoding_base': 20000.0
}