#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main script for preprocessing the Criteo dataset.
This script performs data filtering, feature engineering, and sequence generation.
"""

import pandas as pd
import numpy as np
import random
import pickle
import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../configs"))

sys.path.append(CONFIG_DIR)
from config import *


def data_pickup(datapd, camp):
    """
    Filter data based on selected campaign IDs.
    
    Args:
        datapd (pd.DataFrame): Input dataframe
        camp (list): List of campaign IDs to filter
    
    Returns:
        pd.DataFrame: Filtered dataframe containing only selected campaigns
    """
    criteo_process = datapd[datapd.campaign == camp[0]]
    for i in camp[1:]:
        tmp = datapd[datapd.campaign == i]
        criteo_process = pd.concat([criteo_process, tmp], axis=0)
    return criteo_process


def show_feature_dims(criteo_process):
    """
    Display the dimension (number of unique values) for each categorical feature.
    
    Args:
        criteo_process (pd.DataFrame): Processed dataframe
    """
    for i in criteo_process.columns[-9:]:
        print(len(set(criteo_process[i])))


def num_of_users(criteo_process):
    """
    Calculate the number of unique users in the dataset.
    
    Args:
        criteo_process (pd.DataFrame): Processed dataframe
    
    Returns:
        int: Number of unique users
    """
    return len(list(set(criteo_process.uid)))


def pos_neg_ratio(criteo_process):
    """
    Calculate the ratio of positive to negative samples.
    
    Args:
        criteo_process (pd.DataFrame): Processed dataframe
    
    Returns:
        float: Ratio of positive to negative samples
    """
    return len(criteo_process[criteo_process.conversion == 1]) / len(
        criteo_process[criteo_process.conversion == 0]
    )


def data_reput(criteo_process):
    """
    Restructure data into sequential format per user.
    Sequences are split at conversion points for positive samples.
    
    Args:
        criteo_process (pd.DataFrame): Processed dataframe
    
    Returns:
        tuple: (U, C, cat1_9, cost, T, CPO, Y)
            - U: User IDs
            - C: Campaign sequences
            - cat1_9: Categorical feature sequences
            - cost: Cost sequences
            - T: Timestamp sequences
            - CPO: Cost-per-order sequences
            - Y: Labels (0/1)
    """
    users = list(set(criteo_process.uid))
    U = []
    C = []
    cat1_9 = []
    cost = []
    T = []
    Y = []
    CPO = []
    count_1 = 0
    count_0 = 0
    
    for i in users:
        cp = criteo_process[criteo_process.uid == i].reset_index()
        
        if cp['conversion'].tolist().count(1) > 0:
            id_1_list = cp[cp['conversion'] == 1].index.tolist()
            id_start = 0
            id_end = id_1_list[-1]
            
            for id_1 in id_1_list:
                count_1 += 1
                U.append(i)
                tmp = cp.iloc[id_start:id_1 + 1, :]
                
                C.append(tmp.campaign.values.tolist())
                cat_jn = []
                for idx, catp in tmp.iterrows():
                    cat_jn.append(catp[-9:].values.tolist())
                cat1_9.append(cat_jn)
                cost.append(tmp.cost.values.tolist())
                T.append(tmp.timestamp.values.tolist())
                Y.append(1)
                CPO.append(tmp.cpo.values.tolist())
                id_start = id_1 + 1
            
            if id_end < len(cp) - 3:  # Only save list if there are remaining events
                count_0 += 1
                U.append(i)
                tmp = cp.iloc[id_end + 1:, :]
                
                C.append(tmp.campaign.values.tolist())
                cat_jn = []
                for idx, catp in tmp.iterrows():
                    cat_jn.append(catp[-9:].values.tolist())
                cat1_9.append(cat_jn)
                cost.append(tmp.cost.values.tolist())
                T.append(tmp.timestamp.values.tolist())
                Y.append(0)
                CPO.append(tmp.cpo.values.tolist())
        else:
            count_0 += 1
            U.append(i)
            tmp = cp
            C.append(tmp.campaign.values.tolist())
            cat_jn = []
            for idx, catp in tmp.iterrows():
                cat_jn.append(catp[-9:].values.tolist())
            cat1_9.append(cat_jn)
            cost.append(tmp.cost.values.tolist())
            T.append(tmp.timestamp.values.tolist())
            Y.append(0)
            CPO.append(tmp.cpo.values.tolist())
    
    return U, C, cat1_9, cost, T, CPO, Y


def score_algorithm(data):
    """
    Select campaigns based on conversion score.
    Positive conversions add positive weight, negative conversions subtract negative weight.
    
    Args:
        data (pd.DataFrame): Input data
    
    Returns:
        list: Top N campaign IDs based on score
    """
    rank = {}
    s_p = SCORE_ALG_POSITIVE_WEIGHT
    s_n = SCORE_ALG_NEGATIVE_WEIGHT
    
    for i in list(set(data.campaign)):
        rank[i] = 0
    
    for i, row in data.iterrows():
        if row['conversion'] == 1:
            rank[row['campaign']] += s_p
        else:
            rank[row['campaign']] -= s_n
    
    rank = pd.DataFrame(list(rank.items()), columns=['c_id', 'score'])
    rank = rank.sort_values('score', ascending=False)
    camp_top = list(rank.iloc[:SCORE_ALG_TOP_N, 0])
    return camp_top


def longseq_algorithm(data):
    """
    Select campaigns based on average sequence length per user.
    
    Args:
        data (pd.DataFrame): Input data
    
    Returns:
        list: Top N campaign IDs based on average sequence length
    """
    rank = {}
    
    for i in list(set(data.campaign)):
        rank[i] = 0
    
    for i in list(set(data.campaign)):
        userdf = data[data.campaign == i]['uid'].value_counts()
        rank[i] = userdf.mean()
    
    rank_df = pd.DataFrame(list(rank.items()), columns=['c_id', 'score'])
    rank_df = rank_df.sort_values('score', ascending=False)
    camp_top = list(rank_df.iloc[:LONGSEQ_ALG_TOP_N, 0])
    return camp_top


def random_algorithm(data):
    """
    Randomly select campaigns.
    
    Args:
        data (pd.DataFrame): Input data
    
    Returns:
        list: Randomly selected campaign IDs
    """
    return random.sample(list(set(data.campaign)), RANDOM_ALG_SELECT_N)


def encode_features(criteo_process):
    """
    Encode categorical features (uid, campaign, cat1-9) with integer indices.
    
    Args:
        criteo_process (pd.DataFrame): Processed dataframe
    
    Returns:
        pd.DataFrame: Dataframe with encoded categorical features
    """
    users = {}
    camps = {}
    cats = {}
    
    for i in range(9):
        cats[i] = {}
    
    # Create mapping dictionaries
    for idx, u in enumerate(set(criteo_process.uid)):
        users[u] = idx
    for idx, c in enumerate(set(criteo_process.campaign)):
        camps[c] = idx
    for i in range(9):
        for idx, cat in enumerate(set(criteo_process[f'cat{i + 1}'])):
            cats[i][cat] = idx
    
    # Apply encoding
    for idx, row in criteo_process.iterrows():
        criteo_process.loc[idx, 'uid'] = users[row['uid']]
        criteo_process.loc[idx, 'campaign'] = camps[row['campaign']]
        for i in range(9):
            criteo_process.loc[idx, f'cat{i + 1}'] = cats[i][row[f'cat{i + 1}']]
    
    return criteo_process


def filter_and_aggregate(group):
    """
    Aggregate user-level data into sequence format.
    Groups events by user and creates lists of features for each sequence.
    
    Args:
        group (pd.DataFrame): DataFrame group for a single user
    
    Returns:
        pd.Series: Aggregated features in list format
    """
    result = {
        'timestamp_list': group['timestamp'].tolist(),
        'campaign_list': group['campaign'].tolist(),
        'conversion_list': group['conversion'].tolist(),
        'conversion_timestamp_list': group['conversion_timestamp'].tolist(),
        'attribution_list': group['attribution'].tolist(),
        'click_list': group['click'].tolist(),
        'click_pos_list': group['click_pos'].tolist(),
        'click_nb_list': group['click_nb'].tolist(),
        'cost_list': group['cost'].tolist(),
        'cpo_list': group['cpo'].tolist(),
        'cat1_list': group['cat1'].tolist(),
        'cat2_list': group['cat2'].tolist(),
        'cat3_list': group['cat3'].tolist(),
        'cat4_list': group['cat4'].tolist(),
        'cat5_list': group['cat5'].tolist(),
        'cat6_list': group['cat6'].tolist(),
        'cat7_list': group['cat7'].tolist(),
        'cat8_list': group['cat8'].tolist(),
        'cat9_list': group['cat9'].tolist(),
        'max_conversion': group['conversion'].max(),
    }
    return pd.Series(result)


def main(input_dir, output_dir):
    """
    Main processing pipeline.
    
    Args:
        input_dir (str): Directory containing input data file
        output_dir (str): Directory to save processed data
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Construct full data file path
    data_file_path = os.path.join(input_dir, FILE_NAME)
    
    # Read and process data
    print(f"Reading data from: {data_file_path}")
    df = pd.read_csv(data_file_path, sep='\t', compression='zip')
    
    # Select features and sample data (for testing)
    data_raw = df[FEATURES_COLUMNS].head(SAMPLE_SIZE)
    
    # Sort data by user and timestamp
    data_raw_sorted = data_raw.sort_values(['uid', 'timestamp'])
    
    # Aggregate data by user
    train_data = data_raw_sorted.groupby('uid').apply(filter_and_aggregate).reset_index()
    
    # Get feature and label columns
    feature_cols, label_col = [_ for _ in train_data.columns.tolist() if _ not in ['max_conversion',]], ['max_conversion']
    
    # Filter sequences with minimum length
    g2 = train_data[train_data['timestamp_list'].str.len() >= MIN_SEQUENCE_LENGTH]
    
    # Print statistics
    print(f"Shape of filtered data: {g2.shape}")
    print(f"Feature columns: {feature_cols}")
    print(f"Label column: {label_col}")
    
    # Save processed data
    output_file = os.path.join(output_dir, 'processed_data.pkl')
    with open(output_file, 'wb') as f:
        pickle.dump({
            'train_data': train_data,
            'filtered_data': g2,
            'feature_columns': feature_cols,
            'label_column': label_col
        }, f)
    
    print(f"Processed data saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess Criteo dataset')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Directory containing the input data file')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Directory to save processed data')
    
    args = parser.parse_args()
    main(args.input_dir, args.output_dir)