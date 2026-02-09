"""
Test script to verify the model can be built and run
Supports both mock data and real data from prepared npz files
Supports loading from saved checkpoints
"""

import tensorflow.compat.v1 as tf
import numpy as np
import argparse
import os
import config
from data_generator import (
    generate_mock_data,
    create_feed_dict_example,
    create_feed_dict_from_batch,
    RealDataLoader
)

tf.disable_v2_behavior()


def load_checkpoint(sess, saver, checkpoint_dir=config.CHECKPOINT_DIR):
    """
    Load latest checkpoint if exists

    Args:
        sess: TensorFlow session
        saver: TensorFlow Saver object
        checkpoint_dir: Directory containing checkpoints

    Returns:
        True if checkpoint loaded, False otherwise
    """
    latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)
    if latest_checkpoint:
        saver.restore(sess, latest_checkpoint)
        print(f'Restored checkpoint: {latest_checkpoint}')
        return True
    else:
        print('No checkpoint found')
        return False


def test_with_mock_data(checkpoint_dir=None):
    """Test model with randomly generated mock data"""
    print('=== Testing model with mock data ===')

    # Import the train module to build the graph
    import train

    # Create Saver for loading checkpoint
    saver = tf.train.Saver()

    # Create a session
    with tf.Session() as sess:
        # Initialize all variables
        sess.run(tf.global_variables_initializer())

        # Load checkpoint if specified
        if checkpoint_dir:
            if not load_checkpoint(sess, saver, checkpoint_dir):
                print('Warning: No checkpoint found, using initialized weights')

        # Create mock feed dict
        feed_dict = create_feed_dict_example(
            train.input_dict,
            train.labels,
            batch_size=4
        )

        if train.mode == 'train':
            # Run a training step
            _, loss_val = sess.run([train.train_op, train.loss], feed_dict=feed_dict)
            print('Training step completed. Loss:', loss_val)
        else:
            # Run prediction
            pred_vals = sess.run(train.preds, feed_dict=feed_dict)
            print('Prediction completed.')
            for name, pred in zip(train.q_name, pred_vals):
                print(f'{name}: shape={pred.shape}')

    print('=== Mock data test passed ===')


def test_with_real_data(npz_path, num_batches=1, checkpoint_dir=None):
    """Test model with real data from prepared npz file"""
    print(f'=== Testing model with real data from {npz_path} ===')

    # Import the train module to build the graph
    import train

    # Create data loader
    data_loader = RealDataLoader(npz_path, batch_size=config.BATCH_SIZE, shuffle=False)

    # Create Saver for loading checkpoint
    saver = tf.train.Saver()

    # Create a session
    with tf.Session() as sess:
        # Initialize all variables
        sess.run(tf.global_variables_initializer())

        # Load checkpoint if specified
        if checkpoint_dir:
            if not load_checkpoint(sess, saver, checkpoint_dir):
                print('Warning: No checkpoint found, using initialized weights')

        total_loss = 0.0
        batch_count = 0

        # Run batches
        for i, batch_data in enumerate(data_loader):
            if i >= num_batches:
                break

            # Create feed dict from batch
            feed_dict = create_feed_dict_from_batch(
                train.input_dict,
                train.labels,
                batch_data
            )

            if train.mode == 'train':
                # Run a training step
                _, loss_val = sess.run([train.train_op, train.loss], feed_dict=feed_dict)
                total_loss += loss_val
                batch_count += 1
                all_batch = config.BATCH_SIZE * batch_count
                if (i + 1) % 100 == 0:
                    print(f'Batch {i+1}: Loss = {loss_val:.8f}, Avg Loss = {total_loss/all_batch:.8f}')
            else:
                # Run prediction
                pred_vals = sess.run(train.preds, feed_dict=feed_dict)
                print(f'Batch {i+1}: Prediction completed')

        if batch_count > 0:
            all_batch = config.BATCH_SIZE * batch_count
            print(f'Final Average Loss: {total_loss/all_batch:.8f}')

    print('=== Real data test passed ===')


def evaluate_model(npz_path, checkpoint_dir, num_batches=None):
    """
    Evaluate model on data using saved checkpoint

    Args:
        npz_path: Path to prepared data file
        checkpoint_dir: Directory containing checkpoints
        num_batches: Number of batches to evaluate (None for all)
    """
    print(f'=== Evaluating model ===')
    print(f'Data: {npz_path}')
    print(f'Checkpoint: {checkpoint_dir}')

    # Import the train module to build the graph
    import train

    # Create data loader
    data_loader = RealDataLoader(npz_path, batch_size=config.BATCH_SIZE, shuffle=False)

    # Create Saver for loading checkpoint
    saver = tf.train.Saver()

    with tf.Session() as sess:
        # Initialize all variables
        sess.run(tf.global_variables_initializer())

        # Load checkpoint
        if not load_checkpoint(sess, saver, checkpoint_dir):
            print('Error: No checkpoint found for evaluation')
            return

        total_loss = 0.0
        batch_count = 0
        total_batches = num_batches if num_batches else len(data_loader)

        for i, batch_data in enumerate(data_loader):
            if num_batches and i >= num_batches:
                break

            feed_dict = create_feed_dict_from_batch(
                train.input_dict,
                train.labels,
                batch_data
            )

            loss_val = sess.run(train.loss, feed_dict=feed_dict)
            total_loss += loss_val
            batch_count += 1

            if (i + 1) % 100 == 0:
                all_batch = config.BATCH_SIZE * batch_count
                print(f'Evaluated {i+1}/{total_batches} batches, Avg Loss: {total_loss/all_batch:.8f}')

        all_batch = config.BATCH_SIZE * batch_count
        avg_loss = total_loss / all_batch if all_batch > 0 else 0
        print(f'=== Evaluation Complete ===')
        print(f'Total batches: {batch_count}')
        print(f'Average Loss: {avg_loss:.8f}')


def main():
    parser = argparse.ArgumentParser(description='Test and evaluate the model')
    parser.add_argument('--data', type=str, default="../data/processed/data_b/prepared_data.npz",
                        help='Path to prepared .npz file for real data testing')
    parser.add_argument('--batches', type=int, default=3840000000,
                        help='Number of batches to test with real data')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint directory for loading saved model')
    parser.add_argument('--evaluate', action='store_true',
                        help='Run evaluation mode (requires --checkpoint)')
    parser.add_argument('--mock', action='store_true',
                        help='Use mock data instead of real data')
    args = parser.parse_args()

    if args.evaluate:
        if not args.checkpoint:
            print('Error: --checkpoint is required for evaluation mode')
            return
        evaluate_model(args.data, args.checkpoint, args.batches if args.batches != 3840000000 else None)
    elif args.mock:
        test_with_mock_data(checkpoint_dir=args.checkpoint)
    else:
        test_with_real_data(args.data, args.batches, checkpoint_dir=args.checkpoint)


if __name__ == '__main__':
    main()
