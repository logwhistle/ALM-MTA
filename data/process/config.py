"""
Configuration file for the model training
Contains all hyperparameters and model settings
"""

# Training hyperparameters
ADVERSERIAL_WEIGHT = 0.09
DETAIL_WEIGHT = 0.16
LAMBDA_REG = 1.0
LOSS_WEIGHT = 0.12
LR_DENSE = 0.00001
LR_SPARSE = 0.0005
MOCO_WEIGHT = 0.002
MOCO_WEIGHT2 = 0.0001
MOCO_WEIGHT3 = 0.001
TEMPERATURE1 = 50
TEMPERATURE2 = 3.2
TEMPERATURE3 = 2.4
TEMPERATURE4 = 18
TREAT_WEIGHT = 40.0
USER_WEIGHT = 0.5

# Model architecture parameters
WEIGHT_CLIP_SPARSE = 10.0
WEIGHT_CLIP_DENSE = 2.0
MAX_SEQ_LEN = 128
SMALL = 1e-6

# Training settings
BATCH_SIZE = 3840
SEED = 60

NUM_EPOCHS = 10
LOG_INTERVAL = 100  # Log every N steps
SAVE_INTERVAL = 1000  # Save checkpoint every N steps

# Checkpoint settings
CHECKPOINT_DIR = './checkpoints'
CHECKPOINT_PREFIX = 'model'
MAX_TO_KEEP = 5  # Maximum number of checkpoints to keep

# Label configuration
ALL_LABELS = ["is_cuchan"]
LABEL_NUM = 1

# Feature dimensions
USER_ID_DIM = 120
DEVICE_ID_DIM = 120
PHOTO_ID_DIM = 64
AUTHOR_ID_DIM = 64
MUSIC_ID_DIM = 16
MAGIC_FACE_ID_DIM = 16
CLUSTER_ID_DIM = 8
BUCKET_DIM = 8
TIME_DIM = 8
CONTEXT_DIM = 8
MMU_EMBED_DIM = 64

# Upload feature dimensions
UPLOAD_PHOTO_DIM = 64
UPLOAD_DURATION_BUCKET_DIM = 16
UPLOAD_MUSIC_DIM = 16
UPLOAD_MAGIC_DIM = 16

# MLP tower units
MLP_UNITS = [512, 64]
USER_BIAS_UNITS = [128]
TREATMENT_UNITS = [None, None]  # Will be computed dynamically

# Label threshold
LABEL_THRESHOLD = 0.8

# Dense feature scaling factors
MFCTR_SCALE = 0.0073
TWHTR_SCALE = 0.0195
SJCTR_SCALE = 0.0087 * 1.2
MTCOTR_SCALE = 0.0475
MTCTR_SCALE = 0.0591
