"""
Counterfactual Attribution Model
Implementation of the counterfactual attribution framework for marketing attribution
Reference: [Add paper reference here]
"""

import tensorflow as tf
import numpy as np
import pickle
import os
import argparse
import configs.config as config


@tf.custom_gradient
def swish(x):
    """
    Swish activation function: x * sigmoid(x)
    Custom gradient implementation for numerical stability
    
    Args:
        x: Input tensor
        
    Returns:
        y: Swish activation output
        grad: Gradient function
    """
    sigx = tf.nn.sigmoid(x)
    y = x * sigx
    
    def grad(dy):
        """
        Gradient of swish activation
        
        Args:
            dy: Upstream gradient
            
        Returns:
            Gradient with respect to input
        """
        return dy * (y + (1. - y) * sigx)
    
    return y, grad


class CounterfactualAttributionModel:
    """
    Counterfactual Attribution Model for marketing attribution analysis
    
    This model implements a counterfactual framework for attributing conversions
    to marketing campaigns using a neural network architecture with:
    - Treatment effect estimation
    - Inverse probability weighting (IPW)
    - Adversarial learning for mediator adjustment
    - Contrastive learning for representation learning
    """
    
    def __init__(self):
        """
        Initialize the counterfactual attribution model
        """
        self.model_config = config.MODEL_CONFIG
        self.training_config = config.TRAINING_CONFIG
        self.data_config = config.DATA_CONFIG
        self.build_model()
        
    def build_model(self):
        """
        Build the complete model architecture
        """
        # Define input placeholders
        self._define_inputs()
        
        # Implement Fig2: Weighted Sum module
        weighted_output = self._build_weighted_sum_module()
        
        # Implement Fig1: Main network structure
        self._build_main_network(weighted_output)
        
        # Build loss functions and training operations
        self._build_training_ops()
    
    def _define_inputs(self):
        """
        Define input placeholders for the model
        
        Includes:
        - Point-wise features (user-level)
        - List-wise features (sequence-level)
        - Treatment indicators
        - Training parameters
        """
        # Point-wise features
        self.uid = tf.placeholder(tf.string, [None], name='uid')
        self.max_conversion = tf.placeholder(tf.float32, [None], name='max_conversion')
        
        # List-wise features
        seq_len = self.model_config['max_sequence_length']
        self.timestamp_list = tf.placeholder(tf.float32, [None, seq_len], name='timestamp_list')
        self.campaign_list = tf.placeholder(tf.float32, [None, seq_len], name='campaign_list')
        self.attribution_list = tf.placeholder(tf.float32, [None, seq_len], name='attribution_list')
        self.click_list = tf.placeholder(tf.float32, [None, seq_len], name='click_list')
        self.click_pos_list = tf.placeholder(tf.float32, [None, seq_len], name='click_pos_list')
        self.click_nb_list = tf.placeholder(tf.float32, [None, seq_len], name='click_nb_list')
        self.cost_list = tf.placeholder(tf.float32, [None, seq_len], name='cost_list')
        self.cpo_list = tf.placeholder(tf.float32, [None, seq_len], name='cpo_list')

        # Categorical features (9 categories)
        self.cat1_list = tf.placeholder(tf.float32, [None, seq_len], name='cat1_list')
        self.cat2_list = tf.placeholder(tf.float32, [None, seq_len], name='cat2_list')
        self.cat3_list = tf.placeholder(tf.float32, [None, seq_len], name='cat3_list')
        self.cat4_list = tf.placeholder(tf.float32, [None, seq_len], name='cat4_list')
        self.cat5_list = tf.placeholder(tf.float32, [None, seq_len], name='cat5_list')
        self.cat6_list = tf.placeholder(tf.float32, [None, seq_len], name='cat6_list')
        self.cat7_list = tf.placeholder(tf.float32, [None, seq_len], name='cat7_list')
        self.cat8_list = tf.placeholder(tf.float32, [None, seq_len], name='cat8_list')
        self.cat9_list = tf.placeholder(tf.float32, [None, seq_len], name='cat9_list')
        
        # List of categorical features for easy iteration
        self.cat_lists = [
            self.cat1_list, self.cat2_list, self.cat3_list, self.cat4_list,
            self.cat5_list, self.cat6_list, self.cat7_list, self.cat8_list,
            self.cat9_list
        ]
        
        # Treatment indicator
        self.treatment = tf.placeholder(tf.float32, [None, seq_len], name='treatment')
        
        # Training parameters
        self.learning_rate = tf.placeholder(tf.float32, name='learning_rate')
        self.is_training = tf.placeholder(tf.bool, name='is_training')
    
    def _build_weighted_sum_module(self):
        """
        Implement the weighted sum module (Fig2 in the paper)
        
        Returns:
            weighted_output: Weighted sequence representations
        """
        with tf.variable_scope('weighted_sum_module'):
            # Encode user features
            self.user_features = self._process_user_features()
            
            # Tile user features to match sequence length
            feas = [tf.tile(
                tf.expand_dims(self.user_features, 1),
                multiples=[1, self.model_config['max_sequence_length'], 1]
            )]
            
            # Process sequence features
            sequence_features = [
                self.timestamp_list,
                self.campaign_list,
                self.click_list,
                self.click_nb_list,
            ] + [tf.cast(cat, tf.float32) for cat in self.cat_lists]
            
            # Handle positional encoding for timestamp (first feature)
            for i, feature in enumerate(sequence_features):
                if i == 0:
                    self._get_positional_encoding(self.timestamp_list, dim=self.model_config['d_model'])
                else:
                    feature = tf.expand_dims(feature, axis=-1)
                    feas.append(feature)

            # Shared encoder network
            with tf.variable_scope('shared_encoder', reuse=tf.AUTO_REUSE):
                encoded = self._encoder_network(feas, f'feature_encode')
            
            # Shared gating network
            gate_weights = self._shared_gate_network(feas)
            
            # Contrastive loss for similarity learning
            self.contrastive_loss = self._compute_contrastive_loss(encoded)
            
            return encoded * gate_weights
    
    def _get_positional_encoding(self, time_feature, dim=8):
        """
        Compute positional encoding based on temporal information
        
        Args:
            time_feature: Temporal feature tensor [batch_size, seq_len]
            dim: Dimension of positional encoding
            
        Returns:
            positional_embedding: Positional encoding tensor [batch_size, seq_len, dim]
        """
        time_feature = tf.expand_dims(time_feature, axis=-1)
        d = dim // 2
        
        # Compute denominator for positional encoding
        denominator_powers = tf.constant([
            [self.data_config['positional_encoding_base'] ** (2.0 * i / dim) for i in range(d)]
        ], dtype=tf.float32)
        denominator = tf.concat([denominator_powers, denominator_powers], axis=-1)
        denominator = tf.expand_dims(denominator, axis=0)
        
        # Compute sine and cosine components
        time_feature = tf.cast(time_feature, tf.float32)
        sin_val = tf.sin(time_feature / denominator)
        cos_val = tf.cos(time_feature / denominator)
        
        # Create mask for alternating sine and cosine
        sin_val_mask = tf.tile(
            tf.expand_dims(tf.constant([True, False] * d), axis=0),
            [tf.shape(time_feature)[0], 1]
        )
        sin_val_mask = tf.tile(
            tf.expand_dims(sin_val_mask, axis=1),
            [1, self.model_config['max_sequence_length'], 1]
        )
        
        # Combine sine and cosine components
        positional_embedding = tf.where(sin_val_mask, sin_val, cos_val)
        
        return positional_embedding
    
    def _process_user_features(self):
        """
        Process user features using embedding lookup
        
        Returns:
            user_feature_embedding: User feature representation
        """
        embedding_size = self.model_config['uid_embedding_dim']
        num_hash_buckets = self.model_config['num_hash_buckets']
        
        # Hash user IDs to fixed buckets
        hashed_uid = tf.string_to_hash_bucket_fast(
            self.uid,
            num_hash_buckets
        )
        
        # User ID embedding
        uid_embedding = tf.get_variable(
            'uid_embedding',
            [num_hash_buckets, embedding_size]
        )
        uid_feature = tf.nn.embedding_lookup(uid_embedding, hashed_uid)
        
        return uid_feature
    
    def _encoder_network(self, input_lists, name):
        """
        Encoder network for feature transformation
        
        Args:
            input_lists: List of input feature tensors
            name: Scope name for the encoder
            
        Returns:
            encoded_output: Encoded feature representation
        """
        with tf.variable_scope(f'encoder_{name}'):
            # Concatenate all input features
            inputs = tf.concat(input_lists, axis=-1)
            
            # Multi-layer perceptron encoder
            hidden = tf.layers.dense(
                inputs,
                32,
                activation=swish,
                kernel_regularizer=tf.contrib.layers.l2_regularizer(self.training_config['l2_regularization'])
            )
            
            output = tf.layers.dense(
                hidden,
                1,
                activation=None,
                kernel_regularizer=tf.contrib.layers.l2_regularizer(self.training_config['l2_regularization'])
            )
            
            return tf.reshape(output, [-1, self.model_config['max_sequence_length']])
    
    def _shared_gate_network(self, inputs_list):
        """
        Shared gating network for attention weighting
        
        Args:
            inputs_list: List of input feature tensors
            
        Returns:
            gate_weights: Attention weights for sequence elements
        """
        with tf.variable_scope('shared_gate'):
            # Concatenate all input features
            concatenated = tf.concat(inputs_list, axis=-1)
            
            # Compute gating weights
            hidden = tf.layers.dense(
                concatenated,
                32,
                activation=swish,
                kernel_regularizer=tf.contrib.layers.l2_regularizer(self.training_config['l2_regularization'])
            )
            
            gate_logits = tf.layers.dense(
                hidden,
                1,
                activation=None,
                kernel_regularizer=tf.contrib.layers.l2_regularizer(self.training_config['l2_regularization'])
            )
            
            # Softmax normalization for attention weights
            gate_weights = tf.nn.softmax(gate_logits, axis=-1)
            
            return tf.reshape(gate_weights, [-1, self.model_config['max_sequence_length']])
    
    def _compute_contrastive_loss(self, encoder_outputs):
        """
        Compute contrastive loss for representation learning
        
        Args:
            encoder_outputs: Encoded feature representations
            
        Returns:
            contrastive_loss: Contrastive learning loss
        """
        # Create diagonal matrix for positive pairs
        self.contrastive_labels = tf.linalg.diag(tf.ones_like(tf.reshape(self.max_conversion, [-1])))
        
        # Compute similarity matrix
        similarity_matrix = tf.matmul(encoder_outputs, encoder_outputs, transpose_b=True)
        
        # Compute contrastive loss
        contrastive_loss = tf.reduce_mean(
            tf.nn.softmax_cross_entropy_with_logits(
                labels=self.contrastive_labels,
                logits=similarity_matrix
            )
        )
        
        return contrastive_loss * self.training_config['contrastive_weight_coef']
    
    def _build_main_network(self, weighted_output):
        """
        Build the main network architecture (Fig1 in the paper)
        
        Args:
            weighted_output: Weighted sequence representations from weighted sum module
        """
        with tf.variable_scope('main_network'):
            # Backdoor adjustment and Inverse Probability Weighting (IPW)
            # ipw_weights, dml_out = self._compute_ipw_weights(self.user_features)
            dml_in, dml_out = self._compute_dml_weights(self.user_features, weighted_output)
            self.dml_loss = tf.reduce_mean(tf.square(dml_out - self.max_conversion))
            self.dml_in_loss = tf.reduce_mean(tf.square(weighted_output - dml_in))

            # Treatment effect processing
            # treatment_effect = self._process_treatment(weighted_output, ipw_weights)
            treatment_effect = tf.expand_dims(weighted_output - tf.stop_gradient(dml_in), -1)
            # treatment_effect = tf.expand_dims(
            #     tf.tile(treatment_effect, [1, self.model_config['max_sequence_length']]),
            #     -1
            # )
            
            # Mediator features (Y')
            mediator_features = tf.concat([
                tf.expand_dims(self.attribution_list, -1),
                tf.expand_dims(self.click_pos_list, -1),
                tf.expand_dims(self.cost_list, -1),
                tf.expand_dims(self.cpo_list, -1)
            ], axis=-1)
            
            # Aggregate sequence features
            sequence_features = tf.concat([
                treatment_effect,
                mediator_features,
            ], axis=-1)
            
            # Generate mediator representation
            sequence_mediator = self._generate_mediator(sequence_features)
            
            # Weighted sequence aggregation
            sequence_representation = self._aggregate_sequence(sequence_mediator)

            # Adversarial learning to remove mediator influence
            adversarial_logit = tf.reshape(
                self._adversarial_mediation(mediator_features, sequence_representation),
                [-1]
            )
            
            # Final prediction with counterfactual adjustment
            self.prediction = tf.nn.sigmoid(
                sequence_representation - adversarial_logit + tf.reshape(tf.stop_gradient(dml_out), [-1])
            )
            self.prediction = tf.reshape(self.prediction, [-1])
            
            # Store network output for inference
            self.store_nn_output = tf.identity(
                tf.nn.sigmoid(sequence_representation),
                name='store_nn_output'
            )
    
    def _process_treatment(self, weighted_output, ipw_weights):
        """
        Process treatment effects with IPW adjustment
        
        Args:
            weighted_output: Weighted sequence representations
            ipw_weights: Inverse probability weights
            
        Returns:
            treatment_interaction: Treatment-adjusted representations
        """
        with tf.variable_scope('treatment_processing'):
            # Apply IPW weights to treatment effects
            treatment_interaction = tf.expand_dims(
                tf.tile(ipw_weights, [1, self.model_config['max_sequence_length']]) * weighted_output,
                -1
            )
            
            return treatment_interaction
    
    def _compute_ipw_weights(self, user_features):
        """
        Compute Inverse Probability Weights (IPW)
        
        Args:
            user_features: User feature representations
            
        Returns:
            ipw_weights: Inverse probability weights
            dml_out: Double machine learning output
        """
        with tf.variable_scope('ipw_weights'):
            # Propensity score estimation
            propensity_logits = tf.layers.dense(user_features, 1, activation=None)
            propensity_score = tf.nn.sigmoid(propensity_logits)
            
            # IPW weight calculation
            ipw_weights = 1.0 / (propensity_score + 1e-8)
            
            # Weight clipping to prevent extreme values
            ipw_weights = tf.clip_by_value(
                ipw_weights,
                self.training_config['clip_value_min'],
                self.training_config['clip_value_max']
            )

            # Double machine learning component
            dml_out = tf.layers.dense(user_features, 1, activation=None)
            
            return ipw_weights, dml_out
    
    def _compute_dml_weights(self, user_features, weighted_output):
        """
        Compute Double Machine Learning (DML)
        
        Args:
            user_features: User feature representations
            
        Returns:
            dml_in: Double machine learning input
            dml_out: Double machine learning output
        """
        with tf.variable_scope('weights'):
            # Double machine learning component
            # logits_hid = tf.layers.dense(tf.tile(tf.expand_dims(user_features, -1), [1, self.model_config['max_sequence_length'], 1]), weighted_output.shape[-1]//2, activation=swish)
            # logits_hid = tf.layers.dense(tf.expand_dims(user_features, -1), weighted_output.shape[-1]//2, activation=swish)
            logits_hid = tf.layers.dense(user_features, weighted_output.shape[-1]//2, activation=swish)
            dml_in = tf.layers.dense(logits_hid, weighted_output.shape[-1], activation=None)

            # Double machine learning component
            dml_out = tf.layers.dense(user_features, 1, activation=None)
            
            return dml_in, dml_out
    
    def _adversarial_mediation(self, mediator_features, sequence_representation):
        """
        Adversarial learning to remove mediator influence
        
        Args:
            mediator_features: Mediator feature representations
            sequence_representation: Main sequence representations
            
        Returns:
            adversarial_prediction: Adversarial prediction
        """
        with tf.variable_scope('adversarial_mediation'):
            # Mediator encoding
            adversarial_hid = tf.reshape(
                tf.layers.dense(mediator_features, 1, activation=swish),
                [-1, self.model_config['max_sequence_length']]
            )
            adversarial_pred = tf.reduce_sum(
                adversarial_hid * tf.nn.sigmoid(adversarial_hid),
                axis=1,
                keep_dims=True
            )
            
            # Adversarial loss
            self.adversarial_loss = tf.reduce_mean(
                tf.square(adversarial_pred - sequence_representation)
            )
            
            return tf.stop_gradient(adversarial_pred)
    
    def _generate_mediator(self, sequence_features):
        """
        Generate mediator representations from sequence features
        
        Args:
            sequence_features: Concatenated sequence features
            
        Returns:
            mediator: Mediator representation
        """
        with tf.variable_scope('sequence_aggregation'):
            M_3d = tf.layers.dense(sequence_features, 1, activation=None)
            mediator = tf.reshape(M_3d, [-1, self.model_config['max_sequence_length']])
            
            return mediator
    
    def _aggregate_sequence(self, sequence_features):
        """
        Aggregate sequence representations to a single point
        
        Args:
            sequence_features: Sequence feature representations
            
        Returns:
            aggregated: Aggregated sequence representation
        """
        with tf.variable_scope('sequence_aggregation'):
            # Attention-based aggregation
            aggregated = tf.reduce_sum(
                sequence_features * tf.nn.sigmoid(sequence_features),
                axis=-1
            )
            
            return aggregated
    
    def _build_training_ops(self):
        """
        Build training operations and loss functions
        """
        # Main task loss (binary cross-entropy)
        self.main_loss = tf.losses.log_loss(
            self.max_conversion,
            self.prediction,
            tf.ones_like(self.prediction),
            reduction=tf.losses.Reduction.SUM
        )
        
        # Regularization loss
        reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
        self.reg_loss = tf.add_n(reg_losses) if reg_losses else 0.0
        
        # Total loss with component weights
        self.total_loss = (
            self.main_loss +
            self.training_config['adversarial_weight'] * self.adversarial_loss +
            self.training_config['contrastive_weight'] * self.contrastive_loss +
            self.training_config['reg_weight'] * self.reg_loss +
            self.training_config['dml_weight'] * (self.dml_loss + self.dml_in_loss)
        )
        
        # Optimizer
        optimizer = tf.train.AdamOptimizer(self.learning_rate)
        
        # Training operation
        self.train_op = optimizer.minimize(self.total_loss)
        
        # Evaluation metrics
        self.bce = self.main_loss
        self.mae = tf.reduce_mean(tf.abs(self.prediction - self.max_conversion))


def create_model():
    """
    Create and return a CounterfactualAttributionModel instance
    
    Returns:
        model: Initialized counterfactual attribution model
    """
    model = CounterfactualAttributionModel()
    return model


def pad_or_truncate(seq, max_len, padding_value=0):
    """
    Pad or truncate a sequence to fixed length
    
    Args:
        seq: Input sequence
        max_len: Maximum sequence length
        padding_value: Value used for padding
        
    Returns:
        Processed sequence with fixed length
    """
    seq = seq[:max_len]
    if len(seq) < max_len:
        seq = seq + [padding_value] * (max_len - len(seq))
    return seq


def df_to_generator(df, feature_cols, label_col, batch_size=32, shuffle=True):
    """
    Convert DataFrame to data generator for training
    
    Args:
        df: Input DataFrame
        feature_cols: List of feature column names
        label_col: Label column name
        batch_size: Batch size for training
        shuffle: Whether to shuffle data
        
    Yields:
        batch_features: Batch of feature data
        batch_labels: Batch of labels
    """
    # Identify list columns (ending with '_list')
    list_cols = [c for c in df.columns if c.endswith('_list')]
    
    # Pad/truncate list columns to fixed length
    for col in list_cols:
        df[col] = df[col].apply(
            lambda x: pad_or_truncate(x, config.MODEL_CONFIG['max_sequence_length'])
        )

    num_samples = len(df)
    indexes = np.arange(num_samples)

    while True:
        if shuffle:
            np.random.shuffle(indexes)
            
        for start_idx in range(0, num_samples, batch_size):
            end_idx = start_idx + batch_size
            batch_idx = indexes[start_idx:end_idx]
            
            # Build batch feature dictionary
            batch_features = {}
            for col in feature_cols:
                column_data = df.iloc[batch_idx][col].values
                if col in list_cols or isinstance(column_data[0], (list, np.ndarray)):
                    batch_features[col] = np.stack(column_data)
                else:
                    batch_features[col] = np.array(column_data)
            
            # Extract labels
            batch_labels = df.iloc[batch_idx][label_col].values
            
            yield batch_features, batch_labels.reshape(-1)


def load_data_from_pickle(data_path):
    """
    Load data from pickle file
    
    Args:
        data_path: Path to the processed_data.pkl file
        
    Returns:
        train_data: Training data DataFrame
        feature_cols: List of feature column names
        label_col: Label column name
        
    Raises:
        FileNotFoundError: If the pickle file does not exist
        KeyError: If the pickle file does not contain required keys
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    with open(data_path, 'rb') as f:
        data_dict = pickle.load(f)
    
    # Check for required keys
    required_keys = ['train_data', 'feature_columns', 'label_column']
    for key in required_keys:
        if key not in data_dict:
            raise KeyError(f"Missing required key in pickle file: {key}")
    
    return data_dict['train_data'], data_dict['feature_columns'], data_dict['label_column']


def train_model(model, session, data_generator, num_epochs):
    """
    Training function for the counterfactual attribution model
    
    Args:
        model: CounterfactualAttributionModel instance
        session: TensorFlow session
        data_generator: Data generator function
        num_epochs: Number of training epochs
    """
    for epoch in range(num_epochs):
        total_loss = 0
        total_bce, total_adv, total_contras, total_reg, total_dml = 0, 0, 0, 0, 0
        batch_count = 0
        batch_size = config.TRAINING_CONFIG['batch_size']
        
        for step, (batch_data, batch_y) in enumerate(data_generator):
            # Prepare feed dictionary
            feed_dict = {
                model.uid: batch_data['uid'].astype(str),
                # model.max_conversion: batch_data['max_conversion'].astype(np.float),
                model.max_conversion: batch_y.astype(np.float),
                model.timestamp_list: batch_data['timestamp_list'].astype(np.float),
                model.campaign_list: batch_data['campaign_list'].astype(np.float),
                model.attribution_list: batch_data['attribution_list'].astype(np.float),
                model.click_list: batch_data['click_list'].astype(np.float),
                model.click_pos_list: batch_data['click_pos_list'].astype(np.float),
                model.click_nb_list: batch_data['click_nb_list'].astype(np.float),
                model.cost_list: batch_data['cost_list'].astype(np.float),
                model.cpo_list: batch_data['cpo_list'].astype(np.float),
                model.learning_rate: config.TRAINING_CONFIG['learning_rate'],
                model.is_training: True
            }
            
            # Add categorical features
            for i in range(1, 10):
                feed_dict[getattr(model, f'cat{i}_list')] = batch_data[f'cat{i}_list'].astype(np.float)
            
            # Run training step
            _, loss, bce, adv, contras, reg, dml = session.run(
                [
                    model.train_op,
                    model.total_loss,
                    model.bce,
                    model.adversarial_loss,
                    model.contrastive_loss,
                    model.reg_loss,
                    model.dml_loss
                ],
                feed_dict=feed_dict
            )
            
            # Accumulate losses
            total_loss += loss
            total_bce += bce
            total_adv += config.TRAINING_CONFIG['adversarial_weight'] * adv
            total_contras += config.TRAINING_CONFIG['contrastive_weight'] * contras
            total_reg += config.TRAINING_CONFIG['reg_weight'] * reg
            total_dml += config.TRAINING_CONFIG['dml_weight'] * dml
            batch_count += 1

            # Log training progress
            print(f'Step {step+1}, Loss: {total_loss/(batch_count * batch_size):.4f}, '
                  f'BCE: {total_bce/(batch_count * batch_size):.4f}, ADV: {total_adv/(batch_count * batch_size):.4f}, '
                  f'CON: {total_contras/(batch_count * batch_size):.4f}, REG: {total_reg/(batch_count * batch_size):.4f}, '
                  f'DML: {total_dml/(batch_count * batch_size):.4f}')
        
        # Log epoch summary
        print(f'Epoch {epoch+1}, Loss: {total_loss/(batch_count * batch_size):.4f}, '
              f'MSE: {total_bce/(batch_count * batch_size):.4f}')


def parse_arguments():
    """
    Parse command line arguments
    
    Returns:
        args: Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description='Train Counterfactual Attribution Model')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to processed_data.pkl file')
    parser.add_argument('--num_epochs', type=int, default=config.TRAINING_CONFIG['num_epochs'],
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=config.TRAINING_CONFIG['batch_size'],
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=config.TRAINING_CONFIG['learning_rate'],
                       help='Learning rate for optimizer')
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='Directory to save model outputs')
    
    return parser.parse_args()


def main():
    """
    Main function to train the model
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Update config with command line arguments
    config.TRAINING_CONFIG['num_epochs'] = args.num_epochs
    config.TRAINING_CONFIG['batch_size'] = args.batch_size
    config.TRAINING_CONFIG['learning_rate'] = args.learning_rate
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data from pickle file
    print(f"Loading data from {args.data_path}")
    train_data, feature_cols, label_col = load_data_from_pickle(args.data_path)
    print(f"Data loaded successfully. Shape: {train_data.shape}")
    print(f"Feature columns: {feature_cols}")
    print(f"Label column: {label_col}")
    
    # Initialize model
    print("Initializing model...")
    model = create_model()
    
    # Initialize TensorFlow session
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        
        # Create data generator
        data_generator = df_to_generator(
            train_data,
            feature_cols,
            label_col,
            batch_size=config.TRAINING_CONFIG['batch_size']
        )
        
        # Train model
        print("Starting training...")
        train_model(model, sess, data_generator, num_epochs=config.TRAINING_CONFIG['num_epochs'])
        
        # Save model
        print(f"Saving model to {args.output_dir}")
        saver = tf.train.Saver()
        saver.save(sess, os.path.join(args.output_dir, 'counterfactual_attribution_model.ckpt'))
        print("Training completed and model saved.")


if __name__ == "__main__":
    main()