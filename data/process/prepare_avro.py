"""
Data preparation script for reading Avro files and preparing data for training
Handles reshaping of flattened arrays to proper tensor dimensions
"""

import numpy as np
import os

# Try to import fastavro for Avro reading
try:
    import fastavro
    HAS_FASTAVRO = True
except ImportError:
    HAS_FASTAVRO = False
    print("Warning: fastavro not installed. Install with: pip install fastavro")

import config


# Feature dimensions
USER_FEA_DIM = 288
USER_ITEM_FEA_DIM = 192
BUCKET_DIM = 8
MAX_SEQ_LEN = config.MAX_SEQ_LEN  # 128

UPLOAD_PHOTO_DIM = 64
UPLOAD_MUSIC_DIM = 16
UPLOAD_MAGIC_DIM = 16
UPLOAD_PHOTO_EMB_DIM = 64


# Column name to shape mapping
# Format: (column_name, target_shape_without_batch, dtype)
COLUMN_SHAPES = {
    # Main features
    'user_fea': ((USER_FEA_DIM,), np.float32),
    'user_item_fea': ((MAX_SEQ_LEN, USER_ITEM_FEA_DIM), np.float32),

    # Bucket features
    'is_complete_play_list': ((MAX_SEQ_LEN, BUCKET_DIM), np.float32),
    'play_duration_bucket_list': ((MAX_SEQ_LEN, BUCKET_DIM), np.float32),
    'photo_duration_bucket_list': ((MAX_SEQ_LEN, BUCKET_DIM), np.float32),
    'comment_stay_duration_bucket_list': ((MAX_SEQ_LEN, BUCKET_DIM), np.float32),

    # Time features
    'client_timestamp_diff_list': ((MAX_SEQ_LEN,), np.float32),

    # CTR features
    'sjctr_list': ((MAX_SEQ_LEN,), np.float32),
    'mtcotr_list': ((MAX_SEQ_LEN,), np.float32),
    'fjctr_list': ((MAX_SEQ_LEN,), np.float32),
    'mtctr_list': ((MAX_SEQ_LEN,), np.float32),
    'twhtr_list': ((MAX_SEQ_LEN,), np.float32),
    'mfctr_list': ((MAX_SEQ_LEN,), np.float32),
    'mtjtr_list': ((MAX_SEQ_LEN,), np.float32),

    # Label features
    'sjctr_label_list': ((MAX_SEQ_LEN,), np.float32),
    'sjctr_label_delay_list': ((MAX_SEQ_LEN,), np.float32),
    'sjctr_label_v8_list': ((MAX_SEQ_LEN,), np.float32),
    'mtcotr_label_list': ((MAX_SEQ_LEN,), np.float32),
    'mtcotr_label_delay_list': ((MAX_SEQ_LEN,), np.float32),
    'mtctr_label_list': ((MAX_SEQ_LEN,), np.float32),
    'twhtr_label_list': ((MAX_SEQ_LEN,), np.float32),
    'mtjtr_label_delay_list': ((MAX_SEQ_LEN,), np.float32),
    'swplc_label_list': ((MAX_SEQ_LEN,), np.float32),
    'swmusic_label_list': ((MAX_SEQ_LEN,), np.float32),

    # Upload features
    'upload_last_photo_input': ((UPLOAD_PHOTO_DIM,), np.float32),
    'upload_last_music_input': ((UPLOAD_MUSIC_DIM,), np.float32),
    'upload_last_magic_input': ((UPLOAD_MAGIC_DIM,), np.float32),
    'upload_last_photo_emb_input': ((UPLOAD_PHOTO_EMB_DIM,), np.float32),

    # Judge features
    'photo_judge': ((1,), np.float32),
    # Note: music_judge is not in the actual data, will be filled with zeros
    'magic_judge': ((1,), np.float32),

    # Label
    'label': ((1,), np.float32),
}


def reshape_column(data, target_shape, dtype=np.float32):
    """
    Reshape flattened array data to target shape

    Args:
        data: List or array of flattened data, one per sample
        target_shape: Target shape without batch dimension
        dtype: Target data type

    Returns:
        Reshaped numpy array with shape (batch_size, *target_shape)
    """
    batch_size = len(data)

    # Convert to numpy array
    if isinstance(data[0], (list, np.ndarray)):
        # Data is already array-like per row
        arr = np.array([np.array(row, dtype=dtype) for row in data])
    else:
        # Data is scalar per row
        arr = np.array(data, dtype=dtype)
        if len(target_shape) == 1 and target_shape[0] == 1:
            arr = arr.reshape(-1, 1)
        return arr

    # Calculate expected flattened size
    expected_size = np.prod(target_shape)

    # Reshape each row
    result = np.zeros((batch_size, *target_shape), dtype=dtype)
    for i, row in enumerate(arr):
        if len(row) == expected_size:
            result[i] = row.reshape(target_shape)
        else:
            # Handle size mismatch - truncate or pad
            if len(row) > expected_size:
                result[i] = row[:expected_size].reshape(target_shape)
            else:
                flat_result = np.zeros(expected_size, dtype=dtype)
                flat_result[:len(row)] = row
                result[i] = flat_result.reshape(target_shape)

    return result


def read_avro_file(file_path):
    """
    Read an Avro file and return as dictionary of numpy arrays

    Args:
        file_path: Path to Avro file

    Returns:
        Dictionary mapping column names to numpy arrays with proper shapes
    """
    if not HAS_FASTAVRO:
        raise ImportError("fastavro is required to read Avro files. Install with: pip install fastavro")

    # Read Avro file
    print(f"Reading Avro file: {file_path}")
    records = []
    with open(file_path, 'rb') as f:
        reader = fastavro.reader(f)
        for record in reader:
            records.append(record)

    print(f"Read {len(records)} records from Avro file")

    # Convert records to column-oriented format
    columns = {}
    if len(records) > 0:
        # Get all column names from first record
        all_columns = list(records[0].keys())
        for col in all_columns:
            columns[col] = [record.get(col) for record in records]

    result = {}

    for col_name, (target_shape, dtype) in COLUMN_SHAPES.items():
        if col_name in columns:
            data = columns[col_name]
            result[col_name] = reshape_column(data, target_shape, dtype)
            print(f"Loaded {col_name}: shape={result[col_name].shape}, dtype={result[col_name].dtype}")
        else:
            print(f"Warning: Column {col_name} not found in Avro file")

    return result


def read_avro_files_from_directory(dir_path, pattern="*.avro"):
    """
    Read all Avro files from a directory and concatenate them

    Args:
        dir_path: Path to directory containing Avro files
        pattern: Glob pattern for Avro files

    Returns:
        Dictionary mapping column names to numpy arrays with proper shapes
    """
    import glob

    # Find all Avro files
    avro_files = sorted(glob.glob(os.path.join(dir_path, pattern)))
    print(os.path.join(dir_path, pattern))
    if not avro_files:
        raise ValueError(f"No Avro files found in {dir_path} with pattern {pattern}")

    print(f"Found {len(avro_files)} Avro files")

    # Read and concatenate all files
    all_data = None
    for file_path in avro_files:
        data = read_avro_file(file_path)
        if all_data is None:
            all_data = data
        else:
            # Concatenate along batch dimension
            for key in all_data:
                if key in data:
                    all_data[key] = np.concatenate([all_data[key], data[key]], axis=0)

    return all_data


def prepare_batch(data_dict, batch_indices):
    """
    Extract a batch from the data dictionary

    Args:
        data_dict: Dictionary of numpy arrays
        batch_indices: Indices to extract

    Returns:
        Dictionary of batch data
    """
    batch = {}
    for key, arr in data_dict.items():
        batch[key] = arr[batch_indices]
    return batch


def save_prepared_data(data_dict, output_path):
    """
    Save prepared data to numpy format

    Args:
        data_dict: Dictionary of numpy arrays
        output_path: Output file path (.npz)
    """
    np.savez(output_path, **data_dict)
    print(f"Saved prepared data to {output_path}")


def load_prepared_data(input_path):
    """
    Load prepared data from numpy format

    Args:
        input_path: Input file path (.npz)

    Returns:
        Dictionary of numpy arrays
    """
    data = np.load(input_path, allow_pickle=True)
    result = {key: data[key] for key in data.files}
    print(f"Loaded prepared data from {input_path}")
    for key, arr in result.items():
        print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
    return result


class DataLoader:
    """
    Data loader for training that yields batches
    """

    def __init__(self, data_dict, batch_size=config.BATCH_SIZE, shuffle=True):
        """
        Initialize data loader

        Args:
            data_dict: Dictionary of numpy arrays
            batch_size: Batch size
            shuffle: Whether to shuffle data
        """
        self.data_dict = data_dict
        self.batch_size = batch_size
        self.shuffle = shuffle

        # Get number of samples from first array
        first_key = list(data_dict.keys())[0]
        self.num_samples = len(data_dict[first_key])
        self.num_batches = (self.num_samples + batch_size - 1) // batch_size

        self.indices = np.arange(self.num_samples)

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

        for i in range(self.num_batches):
            start_idx = i * self.batch_size
            end_idx = min(start_idx + self.batch_size, self.num_samples)
            batch_indices = self.indices[start_idx:end_idx]

            yield prepare_batch(self.data_dict, batch_indices)

    def __len__(self):
        return self.num_batches


def main():
    """
    Main function to demonstrate usage
    """
    import argparse

    parser = argparse.ArgumentParser(description='Prepare data from Avro files')
    parser.add_argument('--input', type=str, required=True,
                        help='Input Avro file path or directory containing Avro files')
    parser.add_argument('--output', type=str, required=True,
                        help='Output npz file path')
    parser.add_argument('--pattern', type=str, default='*.avro',
                        help='Glob pattern for Avro files when input is a directory')
    args = parser.parse_args()

    # Check if input is a file or directory
    if os.path.isfile(args.input):
        print(f"Reading single Avro file: {args.input}")
        data_dict = read_avro_file(args.input)
    elif os.path.isdir(args.input):
        print(f"Reading Avro files from directory: {args.input}")
        data_dict = read_avro_files_from_directory(args.input, args.pattern)
    else:
        raise ValueError(f"Input path does not exist: {args.input}")

    # Save prepared data
    save_prepared_data(data_dict, args.output)

    # Print summary
    first_key = list(data_dict.keys())[0]
    print(f"\nTotal samples: {len(data_dict[first_key])}")
    print("Done!")


if __name__ == '__main__':
    main()
