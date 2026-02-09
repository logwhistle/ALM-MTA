"""
Data generator for creating mock training data or loading real data
Generates synthetic data matching the expected input format
"""

import tensorflow.compat.v1 as tf
import numpy as np
import config

tf.disable_v2_behavior()


# Define input dimensions based on the original feature composition
# user_fea = concat([user_id(120), device_id(120), ipv4(8), network_type(8),
#                    province_name(8), city_name(8), device_brand(8), platform(8)]) = 288
USER_FEA_DIM = 288

# user_item_fea = concat([author_id(64), photo_id(64), csm_type(8), photo_type(8),
#                         product(8), music_id(16), magic_face_id(16), cluster_id(8)]) = 192
USER_ITEM_FEA_DIM = 192

# Bucket feature dimensions
BUCKET_DIM = 8

# Upload feature dimensions
UPLOAD_PHOTO_DIM = 64
UPLOAD_MUSIC_DIM = 16
UPLOAD_MAGIC_DIM = 16
UPLOAD_PHOTO_EMB_DIM = 64


def generate_placeholders():
    """
    Generate TensorFlow placeholders for all inputs

    Returns:
        input_dict: Dictionary of all input placeholders
        labels: Dictionary of label placeholders
    """

    input_dict = {
        # Pre-concatenated user features (batch_size, dim)
        'user_fea': tf.placeholder(tf.float32, [None, USER_FEA_DIM], name='user_fea'),

        # Pre-concatenated user-item features (batch_size, max_seq_len, dim)
        'user_item_fea': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN, USER_ITEM_FEA_DIM], name='user_item_fea'),

        # Bucket features (batch_size, max_seq_len, bucket_dim)
        'is_complete_play_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN, BUCKET_DIM], name='is_complete_play_list'),
        'play_duration_bucket_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN, BUCKET_DIM], name='play_duration_bucket_list'),
        'photo_duration_bucket_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN, BUCKET_DIM], name='photo_duration_bucket_list'),
        'comment_stay_duration_bucket_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN, BUCKET_DIM], name='comment_stay_duration_bucket_list'),

        # Time features (batch_size, max_seq_len)
        'client_timestamp_diff_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='client_timestamp_diff_list'),

        # CTR features (batch_size, max_seq_len)
        'sjctr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='sjctr_list'),
        'mtcotr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtcotr_list'),
        'fjctr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='fjctr_list'),
        'mtctr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtctr_list'),
        'twhtr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='twhtr_list'),
        'mfctr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mfctr_list'),
        'mtjtr_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtjtr_list'),

        # Label features (batch_size, max_seq_len)
        'sjctr_label_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='sjctr_label_list'),
        'sjctr_label_delay_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='sjctr_label_delay_list'),
        'sjctr_label_v8_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='sjctr_label_v8_list'),
        'mtcotr_label_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtcotr_label_list'),
        'mtcotr_label_delay_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtcotr_label_delay_list'),
        'mtctr_label_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtctr_label_list'),
        'twhtr_label_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='twhtr_label_list'),
        'mtjtr_label_delay_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='mtjtr_label_delay_list'),
        'swplc_label_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='swplc_label_list'),
        'swmusic_label_list': tf.placeholder(tf.float32, [None, config.MAX_SEQ_LEN], name='swmusic_label_list'),

        # Upload features (batch_size, dim)
        'upload_last_photo_input': tf.placeholder(tf.float32, [None, UPLOAD_PHOTO_DIM], name='upload_last_photo_input'),
        'upload_last_music_input': tf.placeholder(tf.float32, [None, UPLOAD_MUSIC_DIM], name='upload_last_music_input'),
        'upload_last_magic_input': tf.placeholder(tf.float32, [None, UPLOAD_MAGIC_DIM], name='upload_last_magic_input'),
        'upload_last_photo_emb_input': tf.placeholder(tf.float32, [None, UPLOAD_PHOTO_EMB_DIM], name='upload_last_photo_emb_input'),

        # Judge features (batch_size, 1)
        'photo_judge': tf.placeholder(tf.float32, [None, 1], name='photo_judge'),
        'music_judge': tf.placeholder(tf.float32, [None, 1], name='music_judge'),
        'magic_judge': tf.placeholder(tf.float32, [None, 1], name='magic_judge'),

        # Sequence length (batch_size,)
        'seq_len': tf.placeholder(tf.int64, [None], name='seq_len'),
    }

    # Labels
    labels = {
        'label': tf.placeholder(tf.float32, [None, 1], name='label'),
    }

    return input_dict, labels


# Keep backward compatibility
def generate_mock_data(batch_size=config.BATCH_SIZE):
    """Alias for generate_placeholders for backward compatibility"""
    return generate_placeholders()


def create_feed_dict_from_batch(input_dict, labels, batch_data):
    """
    Create feed dictionary from a batch of real data

    Args:
        input_dict: Dictionary of TensorFlow placeholders
        labels: Dictionary of label placeholders
        batch_data: Dictionary of numpy arrays (from prepare.py)

    Returns:
        feed_dict: Dictionary mapping placeholders to numpy arrays
    """
    feed_dict = {}

    # Map input placeholders
    for key, placeholder in input_dict.items():
        if key in batch_data:
            feed_dict[placeholder] = batch_data[key]
        elif key == 'seq_len':
            # Generate seq_len based on batch size (assume full sequence)
            batch_size = list(batch_data.values())[0].shape[0]
            feed_dict[placeholder] = np.full(batch_size, config.MAX_SEQ_LEN, dtype=np.int64)
        elif key == 'music_judge' and 'music_judge' not in batch_data:
            # Handle missing music_judge - use zeros or derive from other data
            batch_size = list(batch_data.values())[0].shape[0]
            feed_dict[placeholder] = np.zeros((batch_size, 1), dtype=np.float32)

    # Map label placeholders
    for key, placeholder in labels.items():
        if key in batch_data:
            feed_dict[placeholder] = batch_data[key]

    return feed_dict


def create_feed_dict_example(input_dict, labels, batch_size=config.BATCH_SIZE):
    """
    Create a sample feed dictionary with random data for testing

    Args:
        input_dict: Dictionary of TensorFlow placeholders
        labels: Dictionary of label placeholders
        batch_size: Batch size

    Returns:
        feed_dict: Dictionary mapping placeholders to numpy arrays
    """
    feed_dict = {}

    # Generate random data for all inputs
    for key, placeholder in input_dict.items():
        shape = placeholder.shape.as_list()
        shape[0] = batch_size

        if key == 'seq_len':
            # Sequence length should be integers
            feed_dict[placeholder] = np.full(batch_size, config.MAX_SEQ_LEN, dtype=np.int64)
        elif key in ['photo_judge', 'music_judge', 'magic_judge']:
            # Judge features are binary
            feed_dict[placeholder] = np.random.randint(0, 2, shape).astype(np.float32)
        else:
            feed_dict[placeholder] = np.random.randn(*shape).astype(np.float32)

    # Generate labels
    for key, placeholder in labels.items():
        shape = placeholder.shape.as_list()
        shape[0] = batch_size
        feed_dict[placeholder] = np.random.randint(0, 2, shape).astype(np.float32)

    return feed_dict


class RealDataLoader:
    """
    Data loader for real data from prepared npz files
    """

    def __init__(self, npz_path, batch_size=config.BATCH_SIZE, shuffle=True):
        """
        Initialize data loader

        Args:
            npz_path: Path to prepared .npz file
            batch_size: Batch size
            shuffle: Whether to shuffle data
        """
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Load data
        data = np.load(npz_path, allow_pickle=True)
        self.data_dict = {key: data[key] for key in data.files}

        # Get number of samples
        first_key = list(self.data_dict.keys())[0]
        self.num_samples = len(self.data_dict[first_key])
        self.num_batches = (self.num_samples + batch_size - 1) // batch_size

        self.indices = np.arange(self.num_samples)

        print(f"Loaded {self.num_samples} samples from {npz_path}")

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

        for i in range(self.num_batches):
            start_idx = i * self.batch_size
            end_idx = min(start_idx + self.batch_size, self.num_samples)
            batch_indices = self.indices[start_idx:end_idx]

            batch = {}
            for key, arr in self.data_dict.items():
                batch[key] = arr[batch_indices]

            yield batch

    def __len__(self):
        return self.num_batches
