"""
Main training script for the recommendation model
Refactored for academic paper open-source release
"""

from __future__ import print_function
import tensorflow.compat.v1 as tf
import numpy as np
import argparse
from collections import OrderedDict

import config
from data_generator import generate_mock_data, create_feed_dict_example
from data_generator import USER_FEA_DIM, USER_ITEM_FEA_DIM, BUCKET_DIM
from data_generator import UPLOAD_PHOTO_DIM, UPLOAD_MUSIC_DIM, UPLOAD_MAGIC_DIM, UPLOAD_PHOTO_EMB_DIM

tf.disable_v2_behavior()


# Parse arguments
parser = argparse.ArgumentParser(description='Train the recommendation model')
parser.add_argument('--mode', choices=['train', 'test', 'predict'], dest='mode', default='train',
                    help='Running mode: train, test, or predict')
parser.add_argument('--data', type=str, default=None,
                    help='Path to prepared data file (.npz)')
parser.add_argument('--no-resume', action='store_true', dest='no_resume',
                    help='Start training from scratch, ignore existing checkpoints')
args = parser.parse_args()

mode = args.mode
training = mode == 'train'
data_path = args.data
resume_training = not args.no_resume


# Feature dimension offsets in user_fea
# user_fea = concat([user_id(120), device_id(120), ipv4(8), network_type(8),
#                    province_name(8), city_name(8), device_brand(8), platform(8)])
USER_ID_START, USER_ID_END = 0, 120
DEVICE_ID_START, DEVICE_ID_END = 120, 240
USER_OTHER_START = 240  # ipv4 onwards

# Feature dimension offsets in user_item_fea
# user_item_fea = concat([author_id(64), photo_id(64), csm_type(8), photo_type(8),
#                         product(8), music_id(16), magic_face_id(16), cluster_id(8)])
AUTHOR_ID_START, AUTHOR_ID_END = 0, 64
PHOTO_ID_START, PHOTO_ID_END = 64, 128
CSM_TYPE_START, CSM_TYPE_END = 128, 136
PHOTO_TYPE_START, PHOTO_TYPE_END = 136, 144
PRODUCT_START, PRODUCT_END = 144, 152
MUSIC_ID_START, MUSIC_ID_END = 152, 168
MAGIC_FACE_ID_START, MAGIC_FACE_ID_END = 168, 184
CLUSTER_ID_START, CLUSTER_ID_END = 184, 192


def set_seeds(seed=config.SEED):
    """Set random seeds for reproducibility"""
    tf.random.set_random_seed(seed)
    np.random.seed(seed)


@tf.custom_gradient
def sigmoid(x):
    """Custom sigmoid with gradient"""
    y = tf.nn.sigmoid(x)
    def grad(dy):
        return dy * y * (1.0 - y)
    return y, grad


@tf.custom_gradient
def swish(x):
    """Swish activation function with custom gradient"""
    sigx = tf.nn.sigmoid(x)
    y = x * sigx
    def grad(dy):
        return dy * (y + (1. - y) * sigx)
    return y, grad


def KaiLayerNorm(inputs,
                 center=True,
                 scale=True,
                 activation_fn=None,
                 reuse=None,
                 variables_collections=None,
                 outputs_collections=None,
                 trainable=True,
                 begin_norm_axis=1,
                 begin_params_axis=-1,
                 scope=None):
    """Layer normalization implementation"""
    from tensorflow.contrib.layers.python.layers import utils
    from tensorflow.python.framework import ops
    from tensorflow.python.ops import init_ops
    from tensorflow.python.ops import variable_scope
    from tensorflow.python.ops import nn

    with variable_scope.variable_scope(scope, 'LayerNorm', [inputs], reuse=reuse) as sc:
        inputs = ops.convert_to_tensor(inputs)
        inputs_shape = inputs.shape
        inputs_rank = inputs_shape.ndims
        if inputs_rank is None:
            raise ValueError('Inputs %s has undefined rank.' % inputs.name)
        dtype = inputs.dtype.base_dtype
        if begin_norm_axis < 0:
            begin_norm_axis = inputs_rank + begin_norm_axis
        if begin_params_axis >= inputs_rank or begin_norm_axis >= inputs_rank:
            raise ValueError('begin_params_axis (%d) and begin_norm_axis (%d) '
                           'must be < rank(inputs) (%d)' %
                           (begin_params_axis, begin_norm_axis, inputs_rank))
        params_shape = inputs_shape[begin_params_axis:]
        if not params_shape.is_fully_defined():
            raise ValueError(
                'Inputs %s: shape(inputs)[%s:] is not fully defined: %s' %
                (inputs.name, begin_params_axis, inputs_shape))

        beta, gamma = None, None
        if center:
            beta_collections = utils.get_variable_collections(variables_collections, 'beta')
            beta = tf.get_variable(
                'beta',
                shape=params_shape,
                dtype=dtype,
                initializer=init_ops.zeros_initializer(),
                collections=beta_collections,
                trainable=trainable)
        if scale:
            gamma_collections = utils.get_variable_collections(variables_collections, 'gamma')
            gamma = tf.get_variable(
                'gamma',
                shape=params_shape,
                dtype=dtype,
                initializer=init_ops.ones_initializer(),
                collections=gamma_collections,
                trainable=trainable)

        norm_axes = list(range(begin_norm_axis, inputs_rank))
        mean, variance = nn.moments(inputs, norm_axes, keep_dims=True)

        variance_epsilon = 1e-12
        outputs = nn.batch_normalization(
            inputs,
            mean,
            variance,
            offset=beta,
            scale=gamma,
            variance_epsilon=variance_epsilon)
        outputs.set_shape(inputs_shape)
        if activation_fn is not None:
            outputs = activation_fn(outputs)
        return utils.collect_named_outputs(outputs_collections, sc.name, outputs)


def mio_dense_layer(inputs, units, activation, name, weight_name, inputs_extra_name=[], is_bn=False):
    """Dense layer implementation"""
    if not isinstance(inputs, list):
        inputs = [inputs]

    assert (len(inputs) > 0)

    with tf.name_scope(name):
        i = inputs[0]
        rows = tf.shape(i)[0]
        weight = tf.get_variable(weight_name, (i.get_shape()[1] + 1, units))
        bias_input = tf.fill([rows, 1], 1.0, name='bias_input')
        o = tf.matmul(tf.concat([i, bias_input], 1), weight, name=name + '_mul')

        for idx, extra_i in enumerate(inputs[1:]):
            extra_name = str(inputs_extra_name[idx]) if len(inputs_extra_name) >= idx + 1 else str(idx)
            weight = tf.get_variable(weight_name + '_extra_' + extra_name, (extra_i.get_shape()[1], units))
            o = o + tf.matmul(extra_i, weight, name=name + '_extra_mul_' + str(idx))
        
        if is_bn:
            o = KaiLayerNorm(o)

        if activation is not None:
            return activation(o)
        else:
            return o


def simple_dense_network(inputs, units, name, weight_name_template, act=tf.nn.relu, inputs_extra_name=[], is_bn=False):
    """Build a simple dense network"""
    output = inputs
    for i, unit in enumerate(units):
        output = mio_dense_layer(output, unit, act, name='dense_{}_{}'.format(name, i),
                                 weight_name=weight_name_template.format(i + 1), inputs_extra_name=inputs_extra_name, is_bn=is_bn)
    return output


def mlp_tower(tower_name, mlp_input, mlp_units=[512, 256, 256, 64], inputs_extra_name=[], extra_inputs=[], hid_layer=None, position=None):
    """MLP tower for prediction"""
    with tf.name_scope(tower_name):
        mlp_layer = simple_dense_network(mlp_input, mlp_units, tower_name+'_mlp_input', tower_name+'_mlp_param_{}', act=swish, inputs_extra_name=inputs_extra_name, is_bn=True)
        if position is not None:
            mlp_layer += tf.reshape(position, [-1, mlp_units[-1]])
        if hid_layer is not None:
            hid_layer.append(mlp_layer)
        top_layer = mio_dense_layer(mlp_layer, 1, None, tower_name+'_mlp_top_layer', tower_name+'_mlp_top_param', inputs_extra_name=inputs_extra_name)
        return tf.identity(top_layer, name=tower_name+'_logit'), tf.identity(top_layer, name=tower_name+'_ctr')


def get_position_encoding(time_feature, seq_len, d_model):
    """
    Compute positional encoding

    Args:
        time_feature: Time feature tensor
        seq_len: Sequence length
        d_model: Dimension of positional encoding

    Returns:
        position_encoding: Positional encoding matrix
    """
    position = tf.range(seq_len, dtype=tf.float32)[:, tf.newaxis]
    div_term = tf.pow(10000.0, -tf.range(0, d_model, 2, dtype=tf.float32) / d_model)
    angle_rads = position * div_term
    sin_encoding = tf.sin(angle_rads)
    cos_encoding = tf.cos(angle_rads)
    position_encoding = tf.stack([sin_encoding, cos_encoding], axis=-1)
    position_encoding = tf.reshape(position_encoding, (seq_len, d_model))
    position_encoding = tf.tile(tf.expand_dims(position_encoding, axis=0), [tf.shape(time_feature)[0], 1, 1])
    return position_encoding


def bilinear_net(input1, input2, scope=None, reuse=None, trainable=True, act=None, is_bn=False):
    """Bilinear network for feature interaction"""
    from tensorflow.python.framework import ops
    from tensorflow.python.ops import init_ops
    from tensorflow.python.ops import variable_scope

    with variable_scope.variable_scope(scope, 'bilinear_net', [input1, input2], reuse=reuse):
        input1, input2 = ops.convert_to_tensor(input1), ops.convert_to_tensor(input2)
        dtype = input1.dtype.base_dtype
        input1_shape, input2_shape = input1.shape, input2.shape
        input1, input2 = tf.reshape(input1, [-1, input1_shape[-1]]), tf.reshape(input2, [-1, input2_shape[-1]])
        w = tf.get_variable(
            'mlp_param',
            shape=[input2_shape[-1], input1_shape[-1]],
            dtype=dtype,
            initializer=init_ops.glorot_uniform_initializer(),
            trainable=trainable)
        o = input1 * tf.matmul(input2, w)
        if is_bn:
            o = KaiLayerNorm(o)
        if act:
            o = act(o)
        return tf.reshape(o, [-1, config.MAX_SEQ_LEN, input1_shape[-1]])


def cosine_similarity_and_drgrad(gradients1, gradients2, eps=1e-6):
    """Compute cosine similarity and gradient projection"""
    dot_product = tf.reduce_sum(gradients1 * gradients2)
    x1_norm = tf.sqrt(tf.reduce_sum(tf.square(gradients1)) + eps)
    x2_norm = tf.sqrt(tf.reduce_sum(tf.square(gradients2)) + eps)
    cosine = tf.fill(tf.shape(gradients1), dot_product / (x1_norm * x2_norm))
    gradients11 = gradients1 - (dot_product / x2_norm) * gradients1
    gradients1_new = tf.where(cosine >= 0, gradients1, gradients11)
    return cosine, gradients1_new


class CustomAdamOptimizer(tf.train.AdamOptimizer):
    """Custom Adam optimizer with gradient modification"""
    def compute_gradients(self, loss, var_list=None, **kwargs):
        grad = tf.gradients(loss, var_list, unconnected_gradients='zero')
        gradients = list(zip(grad, var_list))

        print('=== Debug: print all variables gradient ===')
        main_grads, new_gradients = [], []
        for grad, var in gradients:
            print("Debug: ", var.name)
            if 'cuchan_upload_mlp_top_param:0' == var.name:
                main_grads.append(grad)
        
        for i, (grad, var) in enumerate(gradients):
            if var.name in ['upload_querys_task2_gate_mlp_param_2:0', 'upload_querys_task3_gate_mlp_param_2:0', 
                           'upload_querys_task4_gate_mlp_param_2:0', 'upload_querys_task5_gate_mlp_param_2:0']:
                _, new_grad = cosine_similarity_and_drgrad(grad, main_grads[0])
                new_gradients.append((new_grad, var))
            else:
                new_gradients.append((grad, var))

        return new_gradients


# Generate data placeholders
print('=== Creating data placeholders ===')
input_dict, labels = generate_mock_data()

# Build input features
print('=== Building input features ===')
with tf.name_scope("input_layer"):
    # Direct inputs from data mapping (fields before ':')
    user_fea = input_dict['user_fea']  # [b, 304]
    user_item_fea = input_dict['user_item_fea']  # [b, n, 192]
    
    # Extract sub-features from user_item_fea for specific operations
    photo_id_input = user_item_fea[:, :, PHOTO_ID_START:PHOTO_ID_END]  # [b, n, 64]
    author_id_input = user_item_fea[:, :, AUTHOR_ID_START:AUTHOR_ID_END]  # [b, n, 64]
    music_id_input = user_item_fea[:, :, MUSIC_ID_START:MUSIC_ID_END]  # [b, n, 16]
    magic_face_id_input = user_item_fea[:, :, MAGIC_FACE_ID_START:MAGIC_FACE_ID_END]  # [b, n, 16]
    cluster_id_input = user_item_fea[:, :, CLUSTER_ID_START:CLUSTER_ID_END]  # [b, n, 8]
    
    # Extract sub-features from user_fea for specific operations
    user_id_64 = user_fea[:, USER_ID_START:USER_ID_START+64]  # [b, 64]
    device_id_64 = user_fea[:, DEVICE_ID_START:DEVICE_ID_START+64]  # [b, 64]
    user_id_input = tf.tile(tf.expand_dims(user_id_64, axis=1), [1, config.MAX_SEQ_LEN, 1])  # [b, n, 64]
    device_id_input = tf.tile(tf.expand_dims(device_id_64, axis=1), [1, config.MAX_SEQ_LEN, 1])  # [b, n, 64]
    
    # User inputs bias (for user bias tower)
    user_inputs_bias = tf.concat([
        user_fea[:, USER_ID_START+57:USER_ID_END],  # user_id[57:]
        user_fea[:, DEVICE_ID_START+57:DEVICE_ID_END],  # device_id[57:]
        user_fea[:, USER_OTHER_START:]  # other user features
    ], axis=-1, name='user_inputs_bias')
    
    # User inputs (tiled to sequence)
    user_inputs = tf.concat([
        user_id_input,
        device_id_input,
        tf.tile(tf.expand_dims(user_fea[:, USER_OTHER_START:], axis=1), [1, config.MAX_SEQ_LEN, 1])
    ], axis=-1, name='user_inputs')
    
    # Bucket features
    is_complete_play_list = input_dict['is_complete_play_list']
    play_duration_bucket_list = input_dict['play_duration_bucket_list']
    photo_duration_bucket_list = input_dict['photo_duration_bucket_list']
    comment_stay_duration_bucket_list = input_dict['comment_stay_duration_bucket_list']
    
    # Time positional encoding
    client_timestamp_diff_list = input_dict['client_timestamp_diff_list']
    time_min_diff_embed = get_position_encoding(client_timestamp_diff_list, config.MAX_SEQ_LEN, 64)
    
    # Upload features
    upload_last_photo_input = input_dict['upload_last_photo_input']
    upload_last_music_input = input_dict['upload_last_music_input']
    upload_last_magic_input = input_dict['upload_last_magic_input']
    upload_last_photo_emb_input = input_dict['upload_last_photo_emb_input']
    
    # Judge features
    photo_judge = input_dict['photo_judge']
    music_judge = input_dict['music_judge']
    magic_judge = input_dict['magic_judge']
    
    # Sequence length
    seq_len = input_dict['seq_len']
    
    # Process CTR features with scaling
    sjctr_list_scaled = tf.expand_dims(input_dict['sjctr_list'] * config.SJCTR_SCALE * 1.2, axis=-1)
    sjctr_t = sjctr_list_scaled * 2 / 1.2
    label_sjctr_t = tf.reshape(tf.greater(sjctr_list_scaled, config.LABEL_THRESHOLD), [-1, config.MAX_SEQ_LEN])
    
    mtcotr_list_scaled = tf.expand_dims(input_dict['mtcotr_list'] * config.MTCOTR_SCALE, axis=-1)
    mtcotr_t = mtcotr_list_scaled * 2
    label_mtcotr_t = tf.reshape(tf.greater(mtcotr_list_scaled, config.LABEL_THRESHOLD), [-1, config.MAX_SEQ_LEN])
    
    mtctr_list_scaled = tf.expand_dims(input_dict['mtctr_list'] * config.MTCTR_SCALE, axis=-1)
    mtctr_t = mtctr_list_scaled * 2
    label_mtctr_t = tf.reshape(tf.greater(mtctr_list_scaled, config.LABEL_THRESHOLD), [-1, config.MAX_SEQ_LEN])
    
    twhtr_list_scaled = tf.expand_dims(input_dict['twhtr_list'] * config.TWHTR_SCALE, axis=-1)
    twhtr_t = twhtr_list_scaled * 2
    label_twhtr_t = tf.reshape(tf.greater(twhtr_list_scaled, config.LABEL_THRESHOLD), [-1, config.MAX_SEQ_LEN])
    
    mfctr_list_scaled = tf.expand_dims(input_dict['mfctr_list'] * config.MFCTR_SCALE, axis=-1)
    mfctr_t = mfctr_list_scaled * 2
    label_mfctr_t = tf.reshape(tf.greater(mfctr_list_scaled, config.LABEL_THRESHOLD), [-1, config.MAX_SEQ_LEN])
    
    # Collect all dense features (removed vlktr_list, consuv_list)
    all_dense = [
        sjctr_list_scaled, mtcotr_list_scaled, mtctr_list_scaled, twhtr_list_scaled, mfctr_list_scaled,
        tf.expand_dims(input_dict['fjctr_list'], axis=-1),
        tf.expand_dims(input_dict['mtjtr_list'], axis=-1),
    ]
    
    photo_dense_inputs = tf.concat(all_dense, name='photo_dense_inputs', axis=-1)
    all_dense_in = tf.reshape(simple_dense_network(tf.reshape(photo_dense_inputs, [-1, len(all_dense)]), 
                                                    [len(all_dense)], 'all_dense_in', 'all_dense_in_mlp_param_{}', act=None), 
                             [-1, config.MAX_SEQ_LEN, len(all_dense)])
    
    # Bilinear interactions
    bil_o = []
    for i1 in [photo_id_input]:
        for i2 in [author_id_input, music_id_input, magic_face_id_input, cluster_id_input]:
            bil_o.append(bilinear_net(i1, i2, act=swish, is_bn=True))
    
    bil_cross_o = []
    for i1 in [user_id_input, device_id_input]:
        for i2 in [photo_id_input]:
            bil_cross_o.append(bilinear_net(i1, i2, act=swish, is_bn=True))
    
    bil = tf.concat(bil_o, axis=-1)
    bil_cross = tf.concat(bil_cross_o, axis=-1)
    
    # Semantic similarity computation
    upload_last_photo_emb_input_ = tf.tile(tf.reshape(upload_last_photo_emb_input, [-1, 1, 64]), [1, config.MAX_SEQ_LEN, 1])
    dot_product = tf.reduce_sum(photo_id_input * upload_last_photo_emb_input_, -1)
    x1_norm = tf.sqrt(tf.reduce_sum(tf.square(photo_id_input), -1) + 1e-6)
    x2_norm = tf.sqrt(tf.reduce_sum(tf.square(upload_last_photo_emb_input_), -1) + 1e-6)
    yuyi_tensor = tf.reshape(dot_product / (x1_norm * x2_norm), [-1, config.MAX_SEQ_LEN])
    label_yuyi_t = tf.greater(yuyi_tensor, 0.8)
    
    # Label processing
    mtcotr_label = tf.cast(input_dict['mtcotr_label_list'], tf.float32)
    mtcotr_label_delay = tf.cast(input_dict['mtcotr_label_delay_list'], tf.float32)
    mtctr1_label = tf.cast(input_dict['mtctr_label_list'], tf.float32)
    mtjtr_label_delay = tf.cast(input_dict['mtjtr_label_delay_list'], tf.float32)
    sjctr_label = tf.cast(input_dict['sjctr_label_list'], tf.float32)
    sjctr_label_delay = tf.cast(input_dict['sjctr_label_delay_list'], tf.float32)
    sjctr_label_v8 = tf.cast(input_dict['sjctr_label_v8_list'], tf.float32)
    swmusic_label = tf.cast(input_dict['swmusic_label_list'], tf.float32)
    swplc_label = tf.cast(input_dict['swplc_label_list'], tf.float32)
    twhtr_label = tf.cast(input_dict['twhtr_label_list'], tf.float32)
    
    labels_dense_input = tf.stack([mtcotr_label, mtcotr_label_delay, mtctr1_label, mtjtr_label_delay, 
                                   sjctr_label, sjctr_label_delay, sjctr_label_v8, swmusic_label, 
                                   swplc_label, twhtr_label], axis=-1)
    label_logical = tf.reduce_any(tf.greater(labels_dense_input, 0.5), axis=-1)
    labels_dense_input = tf.reshape(labels_dense_input, [-1, 10])
    
    labels_dense_input_others = tf.stack([mtcotr_label, mtcotr_label_delay, sjctr_label, sjctr_label_delay, sjctr_label_v8], axis=-1)
    label_logical_others = tf.reduce_any(tf.greater(labels_dense_input_others, 0.5), axis=-1)
    
    # Combined label tensors
    label_from_tensor = tf.where(
        tf.logical_or(tf.logical_or(tf.logical_or(tf.logical_or(tf.logical_or(tf.logical_or(
            label_mfctr_t, label_twhtr_t), label_sjctr_t), label_mtcotr_t), label_mtctr_t), label_yuyi_t), label_logical), 
        tf.ones_like(yuyi_tensor), 
        tf.zeros_like(yuyi_tensor)
    )
    
    yuyi_label_from_tensor = tf.where(label_yuyi_t, tf.ones_like(yuyi_tensor), tf.zeros_like(yuyi_tensor))
    
    music_label_from_tensor = tf.where(
        tf.logical_or(tf.logical_or(label_mtctr_t, tf.greater(mtctr1_label, 0.5)), tf.greater(swmusic_label, 0.5)), 
        tf.ones_like(yuyi_tensor), 
        tf.zeros_like(yuyi_tensor)
    )
    
    magic_label_from_tensor = tf.where(
        tf.logical_or(tf.logical_or(label_twhtr_t, tf.greater(twhtr_label, 0.5)), tf.greater(swplc_label, 0.5)), 
        tf.ones_like(yuyi_tensor), 
        tf.zeros_like(yuyi_tensor)
    )
    
    others_label_from_tensor = tf.where(
        tf.logical_or(tf.logical_or(label_sjctr_t, label_mtcotr_t), label_logical_others), 
        tf.ones_like(yuyi_tensor), 
        tf.zeros_like(yuyi_tensor)
    )
    
    # Senet input: user_inputs + user_item_fea + all_dense_in
    senet_i = tf.concat([user_inputs, user_item_fea, all_dense_in], axis=-1)
    
    # All inputs concatenation
    all_inputs = tf.concat([senet_i, bil, bil_cross, photo_id_input], name='all_inputs', axis=-1)
    pack_all_inputs = tf.reshape(all_inputs, [-1, all_inputs.shape[-1]])
    
    print('all_inputs.shape={}, pack_all_inputs.shape={}'.format(all_inputs.shape, pack_all_inputs.shape))


# Build MLP model
print('=== Building MLP model ===')
with tf.name_scope("mlp_layer"):
    # Sequence length mask
    actual_mask = tf.sequence_mask(seq_len, config.MAX_SEQ_LEN, dtype=tf.float32)
    actual_mask_weight = tf.where(actual_mask > 0.0, tf.ones_like(actual_mask), tf.zeros_like(actual_mask))
    actual_sample_weight = tf.reshape(actual_mask_weight, [-1, 1])
    
    # Treatment/bias network
    pp_i_ = user_inputs
    pp_i = tf.reshape(pp_i_, [-1, pp_i_.shape[-1]])
    seq_weight = simple_dense_network(pp_i, [all_inputs.shape[-1]//2, all_inputs.shape[-1]], 
                                     'treatment_user_bias', 'treatment_user_bias_mlp_param_{}', act=None)
    
    # Hidden layer storage
    hid_layer = []
    
    # Main tower
    raw_listwise_cuchan_upload_logit_, _ = mlp_tower("cuchan_upload", 
                                                      pack_all_inputs - tf.stop_gradient(seq_weight), 
                                                      mlp_units=config.MLP_UNITS, 
                                                      hid_layer=hid_layer, 
                                                      position=time_min_diff_embed)
    
    # Multi-task gates
    yuyi_tensor_ = tf.reshape(yuyi_tensor, [-1, 1])
    
    t2_g = simple_dense_network(tf.concat([hid_layer[0], tf.reshape(photo_id_input, [-1, 64]), 
                                          tf.reshape(cluster_id_input, [-1, 8])], -1), 
                               [64, 1], 'upload_querys_task2_gate', 'upload_querys_task2_gate_mlp_param_{}', act=None)
    
    t3_g = simple_dense_network(tf.concat([hid_layer[0], tf.reshape(music_id_input, [-1, 16])], -1), 
                               [64, 1], 'upload_querys_task3_gate', 'upload_querys_task3_gate_mlp_param_{}', act=None)
    
    t4_g = simple_dense_network(tf.concat([hid_layer[0], tf.reshape(magic_face_id_input, [-1, 16])], -1), 
                               [64, 1], 'upload_querys_task4_gate', 'upload_querys_task4_gate_mlp_param_{}', act=None)
    
    t5_g = simple_dense_network(tf.concat([hid_layer[0], tf.reshape(photo_id_input, [-1, 64]), 
                                          tf.reshape(cluster_id_input, [-1, 8])], -1), 
                               [64, 1], 'upload_querys_task5_gate', 'upload_querys_task5_gate_mlp_param_{}', act=None)
    
    # Task-specific shared layers
    task2_share = simple_dense_network(tf.stop_gradient(tf.concat([hid_layer[0], tf.reshape(photo_id_input, [-1, 64]), 
                                                                   tf.reshape(cluster_id_input, [-1, 8]), 
                                                                   tf.reshape(photo_duration_bucket_list, [-1, 8])], -1)), 
                                      [64], 'upload_querys_task2_share', 'upload_querys_task2_share_mlp_param_{}', act=None)
    
    task3_share = simple_dense_network(tf.stop_gradient(tf.concat([hid_layer[0], tf.reshape(music_id_input, [-1, 16])], -1)), 
                                      [16], 'upload_querys_task3_share', 'upload_querys_task3_share_mlp_param_{}', act=None)
    
    task4_share = simple_dense_network(tf.stop_gradient(tf.concat([hid_layer[0], tf.reshape(magic_face_id_input, [-1, 16])], -1)), 
                                      [16], 'upload_querys_task4_share', 'upload_querys_task4_share_mlp_param_{}', act=None)
    
    task5_share = simple_dense_network(tf.stop_gradient(tf.concat([hid_layer[0], tf.reshape(photo_id_input, [-1, 64]), 
                                                                   yuyi_tensor_], -1)), 
                                      [64], 'upload_querys_task5_share', 'upload_querys_task5_share_mlp_param_{}', act=None)
    
    # Task outputs with gating
    t2 = task2_share * 2 * sigmoid(t2_g) * actual_sample_weight
    t3 = task3_share * 2 * sigmoid(t3_g) * actual_sample_weight
    t4 = task4_share * 2 * sigmoid(t4_g) * actual_sample_weight
    t5 = task5_share * 2 * sigmoid(t5_g) * actual_sample_weight
    
    t2 = tf.reshape(t2, [-1, config.MAX_SEQ_LEN, 64])
    t3 = tf.reshape(t3, [-1, config.MAX_SEQ_LEN, 16])
    t4 = tf.reshape(t4, [-1, config.MAX_SEQ_LEN, 16])
    t5 = tf.reshape(t5, [-1, config.MAX_SEQ_LEN, 64])
    
    t2 = tf.reduce_sum(t2, axis=1)
    t3 = tf.reduce_sum(t3, axis=1)
    t4 = tf.reduce_sum(t4, axis=1)
    t5 = tf.reduce_sum(t5, axis=1)
    
    # Residual and label processing
    sjctr_bucket_input = play_duration_bucket_list
    mtcotr_bucket_input = photo_duration_bucket_list
    
    res1 = simple_dense_network(tf.reshape(tf.concat([sjctr_bucket_input, mtcotr_bucket_input, 
                                                      sjctr_t, mtcotr_t, mtctr_t, twhtr_t, mfctr_t], -1), [-1, 21]), 
                               [6], 'res_sjmt', 'res_sjmt_mlp_param_{}', act=None)
    
    label_input = simple_dense_network(labels_dense_input, [6], 'label_input', 'label_input_mlp_param_{}', act=None)
    
    label_output = simple_dense_network(tf.concat([labels_dense_input, yuyi_tensor_], -1), [1], 
                                       'label_output', 'label_output_mlp_param_{}', act=None)
    label_output = tf.reshape(label_output * actual_sample_weight, [-1, config.MAX_SEQ_LEN])
    label_logit = tf.reduce_sum(label_output * tf.nn.sigmoid(label_output), axis=1, keep_dims=True)
    
    # Final logit combination
    raw_listwise_cuchan_upload_logit = tf.concat([raw_listwise_cuchan_upload_logit_, t2_g, t3_g, t4_g, t5_g, 
                                                  res1, label_input, yuyi_tensor_], -1)
    raw_listwise_cuchan_upload_logit = simple_dense_network(raw_listwise_cuchan_upload_logit, [1], 
                                                            'multi_seq', 'multi_seq_mlp_param_{}', act=None) * actual_sample_weight
    
    # User bias tower
    user_bias, _ = mlp_tower("cuchan_upload_user_bias", user_inputs_bias, mlp_units=config.USER_BIAS_UNITS)
    user_bias_stop = tf.stop_gradient(user_bias)
    
    # Generate listwise predictions
    listwise_cuchan_upload_logit = tf.reshape(raw_listwise_cuchan_upload_logit, [-1, config.MAX_SEQ_LEN])
    listwise_cuchan_upload_ctr = tf.reshape(raw_listwise_cuchan_upload_logit, [-1, config.MAX_SEQ_LEN])
    listwise_cuchan_origin_ctr = sigmoid(listwise_cuchan_upload_ctr)
    listwise_cuchan_upload_ctr = sigmoid(listwise_cuchan_upload_ctr * tf.nn.sigmoid(listwise_cuchan_upload_ctr))
    
    # Task gate CTRs
    t2_g = tf.reshape(t2_g, [-1, config.MAX_SEQ_LEN])
    t2_g_ctr = sigmoid(t2_g)
    t3_g = tf.reshape(t3_g, [-1, config.MAX_SEQ_LEN])
    t3_g_ctr = sigmoid(t3_g)
    t4_g = tf.reshape(t4_g, [-1, config.MAX_SEQ_LEN])
    t4_g_ctr = sigmoid(t4_g)
    t5_g = tf.reshape(t5_g, [-1, config.MAX_SEQ_LEN])
    t5_g_ctr = sigmoid(t5_g)
    
    # Pointwise training
    logit_detail = listwise_cuchan_upload_logit * tf.nn.sigmoid(listwise_cuchan_upload_logit)
    cuchan_upload_logit_detail = tf.reshape(raw_listwise_cuchan_upload_logit_, [-1, config.MAX_SEQ_LEN])
    cuchan_upload_logit = tf.reduce_sum(logit_detail, axis=1, keep_dims=True)
    cuchan_upload_ctr = sigmoid((1 - config.USER_WEIGHT) * (cuchan_upload_logit - label_logit) + config.USER_WEIGHT * user_bias_stop)
    
    print('listwise_cuchan_upload_ctr.shape={}, cuchan_upload_logit.shape={}, cuchan_upload_ctr.shape={}'.format(
        listwise_cuchan_upload_ctr.shape, cuchan_upload_logit.shape, cuchan_upload_ctr.shape))
    
    # Upload keys for contrastive learning
    upload_last_duration_bucket_input = upload_last_photo_input[:, :16]  # Use first 16 dims as duration bucket
    upload_last_duration_input = tf.zeros([tf.shape(upload_last_photo_input)[0], 1])
    
    t2_upload_input = tf.concat([upload_last_photo_input, upload_last_duration_bucket_input, upload_last_duration_input], 
                                name='t2_upload_input', axis=-1)
    t2_upload_keys = simple_dense_network(t2_upload_input, [64], 't2_upload_keys', 't2_upload_keys_mlp_param_{}', act=None)


# Training mode
if mode == 'train':
    print('=== Building training graph ===')
    
    # Labels
    is_cuchan = tf.cast(labels['label'], tf.float32)
    one = tf.ones_like(cuchan_upload_ctr)
    
    is_cuchan_seq = tf.tile(is_cuchan, [1, config.MAX_SEQ_LEN])
    
    user_bias = sigmoid(user_bias)
    octr_logit = tf.nn.sigmoid(tf.reduce_sum(listwise_cuchan_upload_logit, axis=1, keep_dims=True))
    t2_g_ctr_logit = tf.nn.sigmoid(tf.reduce_sum(t2_g, axis=1, keep_dims=True))
    t3_g_ctr_logit = tf.nn.sigmoid(tf.reduce_sum(t3_g, axis=1, keep_dims=True))
    t4_g_ctr_logit = tf.nn.sigmoid(tf.reduce_sum(t4_g, axis=1, keep_dims=True))
    t5_g_ctr_logit = tf.nn.sigmoid(tf.reduce_sum(t5_g, axis=1, keep_dims=True))
    
    # List-wise AUC metrics
    list_logit_ctr = tf.reshape(tf.nn.sigmoid(logit_detail), [-1, 1])
    list_sjcmtcotr = tf.reshape(t2_g_ctr, [-1, 1])
    list_mutr = tf.reshape(t3_g_ctr, [-1, 1])
    list_matr = tf.reshape(t4_g_ctr, [-1, 1])
    list_yuyitr = tf.reshape(t5_g_ctr, [-1, 1])
    
    list_logit_label = tf.reshape(label_from_tensor, [-1, 1])
    list_sjcmtco_label = tf.reshape(others_label_from_tensor, [-1, 1])
    list_mu_label = tf.reshape(music_label_from_tensor, [-1, 1])
    list_ma_label = tf.reshape(magic_label_from_tensor, [-1, 1])
    list_yuyi_label = tf.reshape(yuyi_label_from_tensor, [-1, 1])
    list_weight = tf.reshape(actual_mask_weight, [-1, 1])
    
    # Training targets
    targets = [
        ('cctr', cuchan_upload_ctr, is_cuchan, one, 'auc'),
        ('uctr', user_bias, is_cuchan, one, 'auc'),
    ]
    
    q_name, preds, label_list, weights, auc = zip(*targets)
    
    # Auxiliary loss
    tmp_logit = tf.nn.sigmoid(listwise_cuchan_upload_logit * tf.nn.sigmoid(listwise_cuchan_upload_logit))
    max_logit = tf.math.log1p(tmp_logit)
    labels_reshape = tf.reshape(is_cuchan, [-1])
    moco_labels = tf.linalg.diag(tf.ones_like(labels_reshape))
    
    auxiliary_loss_pos = tf.reduce_mean(tf.where(tf.equal(actual_mask_weight, 1.0), 
                                                 tf.exp(-tf.square(tmp_logit - 0.5) / (2 * 0.6 ** 2)), 
                                                 tf.zeros_like(tmp_logit)), -1)
    auxiliary_loss_neg = tf.reduce_max(max_logit, 1) + config.LAMBDA_REG * tf.reduce_mean(
        tf.square(tf.where(tf.equal(actual_mask_weight, 1.0), tmp_logit, tf.zeros_like(tmp_logit))), -1)
    auxiliary_loss = tf.reduce_sum(tf.where(tf.equal(labels_reshape, 1), auxiliary_loss_pos, auxiliary_loss_neg))
    
    # BCE losses
    bce_loss = tf.losses.log_loss(label_list[:1], preds[:1], weights[:1], reduction=tf.losses.Reduction.SUM)
    user_bias_bce_loss = tf.losses.log_loss(label_list[1:], preds[1:], weights[1:], reduction=tf.losses.Reduction.SUM)
    
    # Contrastive losses
    is_cuchan_tile = tf.tile(is_cuchan * photo_judge, [1, 64])
    labels_reshape_2 = tf.reshape(is_cuchan * photo_judge, [-1])
    t2_upload_keys = tf.where(tf.equal(is_cuchan_tile, 1), t2_upload_keys, tf.zeros_like(t2_upload_keys))
    t2_similarity_matrix = tf.matmul(t2, t2_upload_keys, transpose_b=True) / config.TEMPERATURE1
    t2_moco_loss = tf.reduce_sum(tf.where(tf.equal(labels_reshape_2, 1), 
                                          tf.nn.softmax_cross_entropy_with_logits(labels=moco_labels, logits=t2_similarity_matrix), 
                                          tf.zeros_like(labels_reshape)))
    
    is_cuchan_tile16_3 = tf.tile(is_cuchan * music_judge, [1, 16])
    labels_reshape_3 = tf.reshape(is_cuchan * music_judge, [-1])
    t3_upload_keys = tf.where(tf.equal(is_cuchan_tile16_3, 1), upload_last_music_input, tf.zeros_like(upload_last_music_input))
    t3_similarity_matrix = tf.matmul(t3, t3_upload_keys, transpose_b=True) / config.TEMPERATURE2
    t3_moco_loss = tf.reduce_sum(tf.where(tf.equal(labels_reshape_3, 1), 
                                          tf.nn.softmax_cross_entropy_with_logits(labels=moco_labels, logits=t3_similarity_matrix), 
                                          tf.zeros_like(labels_reshape)))
    
    is_cuchan_tile16_4 = tf.tile(is_cuchan * magic_judge, [1, 16])
    labels_reshape_4 = tf.reshape(is_cuchan * magic_judge, [-1])
    t4_upload_keys = tf.where(tf.equal(is_cuchan_tile16_4, 1), upload_last_magic_input, tf.zeros_like(upload_last_magic_input))
    t4_similarity_matrix = tf.matmul(t4, t4_upload_keys, transpose_b=True) / config.TEMPERATURE3
    t4_moco_loss = tf.reduce_sum(tf.where(tf.equal(labels_reshape_4, 1), 
                                          tf.nn.softmax_cross_entropy_with_logits(labels=moco_labels, logits=t4_similarity_matrix), 
                                          tf.zeros_like(labels_reshape)))
    
    t5_upload_keys = tf.where(tf.equal(is_cuchan_tile, 1), upload_last_photo_emb_input, tf.zeros_like(upload_last_photo_emb_input))
    t5_similarity_matrix = tf.matmul(t5, t5_upload_keys, transpose_b=True) / config.TEMPERATURE4
    t5_moco_loss = tf.reduce_sum(tf.where(tf.equal(labels_reshape_2, 1), 
                                          tf.nn.softmax_cross_entropy_with_logits(labels=moco_labels, logits=t5_similarity_matrix), 
                                          tf.zeros_like(labels_reshape)))
    
    # L2 regularization
    l2_vars = [var for var in tf.trainable_variables() if 'mlp_param' in var.name]
    l2_loss = tf.add_n([tf.nn.l2_loss(var) for var in l2_vars])
    
    # Detail losses
    upload_loss_details = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=label_from_tensor, 
                                                                                 logits=cuchan_upload_logit_detail) * actual_mask_weight)
    all_t2g_loss_details = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=others_label_from_tensor, 
                                                                                  logits=t2_g) * actual_mask_weight)
    music_t3g_loss_details = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=music_label_from_tensor, 
                                                                                    logits=t3_g) * actual_mask_weight)
    magic_t4g_loss_details = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=magic_label_from_tensor, 
                                                                                    logits=t4_g) * actual_mask_weight)
    yuyi_t5g_loss_details = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(labels=yuyi_label_from_tensor, 
                                                                                   logits=t5_g) * actual_mask_weight)
    
    # Adversarial loss
    loss_adverserial = tf.reduce_sum(tf.square(label_logit - cuchan_upload_logit))
    
    # Total loss
    loss = (bce_loss + 
            config.LOSS_WEIGHT * auxiliary_loss + 
            config.TREAT_WEIGHT * user_bias_bce_loss + 
            config.MOCO_WEIGHT2 * t2_moco_loss + 
            config.MOCO_WEIGHT * (t3_moco_loss + t4_moco_loss) + 
            config.MOCO_WEIGHT3 * t5_moco_loss + 
            config.TREAT_WEIGHT * tf.reduce_mean(tf.square(pack_all_inputs - seq_weight)) + 
            l2_loss + 
            config.DETAIL_WEIGHT * (upload_loss_details + all_t2g_loss_details + music_t3g_loss_details + 
                                   magic_t4g_loss_details + yuyi_t5g_loss_details) + 
            config.ADVERSERIAL_WEIGHT * loss_adverserial)
    
    print('=== Setting up optimizers ===')
    
    # Get all trainable variables
    all_vars = tf.trainable_variables()
    
    # Create optimizers with different learning rates
    sparse_optimizer = tf.train.AdagradOptimizer(config.LR_SPARSE)
    dense_optimizer = CustomAdamOptimizer(config.LR_DENSE)
    
    # Since all embeddings are pre-mapped, we only optimize dense variables
    train_op = dense_optimizer.minimize(loss, var_list=all_vars)

    # Create Saver for checkpoint saving
    saver = tf.train.Saver(max_to_keep=config.MAX_TO_KEEP)

    # Global step counter
    global_step = tf.Variable(0, name='global_step', trainable=False)
    increment_global_step = tf.assign_add(global_step, 1)

    print('=== Training graph built successfully ===')
    print('Total trainable variables:', len(all_vars))


# Predict mode
if mode == 'predict':
    print('=== Building prediction graph ===')
    targets = [
        ('cctr', listwise_cuchan_upload_ctr),
        ('octr', listwise_cuchan_origin_ctr),
        ('t2gtr', t2_g_ctr),
        ('t3gtr', t3_g_ctr),
        ('t4gtr', t4_g_ctr),
        ('t5gtr', t5_g_ctr),
    ]
    q_name, preds = zip(*targets)
    print('Prediction targets:', q_name)


print('=== Model building complete ===')
print('Mode:', mode)


# ============================================================================
# Training Loop with Checkpoint Saving
# ============================================================================

def save_checkpoint(sess, saver, step, checkpoint_dir=config.CHECKPOINT_DIR):
    """
    Save model checkpoint

    Args:
        sess: TensorFlow session
        saver: TensorFlow Saver object
        step: Current training step
        checkpoint_dir: Directory to save checkpoints
    """
    import os
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    checkpoint_path = os.path.join(checkpoint_dir, config.CHECKPOINT_PREFIX)
    saver.save(sess, checkpoint_path, global_step=step)
    print(f'Checkpoint saved at step {step}: {checkpoint_path}-{step}')


def load_checkpoint(sess, saver, checkpoint_dir=config.CHECKPOINT_DIR):
    """
    Load latest checkpoint if exists

    Args:
        sess: TensorFlow session
        saver: TensorFlow Saver object
        checkpoint_dir: Directory containing checkpoints

    Returns:
        Starting step number (0 if no checkpoint found)
    """
    import os
    latest_checkpoint = tf.train.latest_checkpoint(checkpoint_dir)
    if latest_checkpoint:
        saver.restore(sess, latest_checkpoint)
        # Extract step number from checkpoint name
        step = int(latest_checkpoint.split('-')[-1])
        print(f'Restored checkpoint: {latest_checkpoint}, starting from step {step}')
        return step
    else:
        print('No checkpoint found, starting from scratch')
        return 0


def run_training(data_path=None, num_epochs=config.NUM_EPOCHS, resume=True):
    """
    Run training loop with checkpoint saving

    Args:
        data_path: Path to prepared data file (.npz), if None uses mock data
        num_epochs: Number of training epochs
        resume: Whether to resume from latest checkpoint
    """
    from data_generator import (
        create_feed_dict_example,
        create_feed_dict_from_batch,
        RealDataLoader
    )

    # Create data loader
    if data_path:
        data_loader = RealDataLoader(data_path, batch_size=config.BATCH_SIZE, shuffle=True)
        num_batches = len(data_loader)
        print(f'Using real data from {data_path}, {num_batches} batches per epoch')
    else:
        data_loader = None
        num_batches = 100  # Mock data: 100 batches per epoch
        print(f'Using mock data, {num_batches} batches per epoch')

    with tf.Session() as sess:
        # Initialize variables
        sess.run(tf.global_variables_initializer())

        # Load checkpoint if resuming
        start_step = 0
        if resume:
            start_step = load_checkpoint(sess, saver)

        total_steps = num_epochs * num_batches
        current_step = start_step
        batch_count = 0

        print(f'Starting training from step {start_step}, total steps: {total_steps}')

        for epoch in range(num_epochs):
            epoch_loss = 0.0
            epoch_steps = 0

            if data_loader:
                # Real data
                batch_iterator = iter(data_loader)
            else:
                # Mock data
                batch_iterator = range(num_batches)

            for batch_idx, batch_data in enumerate(batch_iterator):
                if current_step >= total_steps:
                    break

                # Create feed dict
                if data_loader:
                    feed_dict = create_feed_dict_from_batch(input_dict, labels, batch_data)
                else:
                    feed_dict = create_feed_dict_example(input_dict, labels, batch_size=config.BATCH_SIZE)

                # Run training step
                _, loss_val, step_val = sess.run(
                    [train_op, loss, increment_global_step],
                    feed_dict=feed_dict
                )

                epoch_loss += loss_val
                epoch_steps += 1
                current_step += 1
                batch_count += 1
                all_batch = config.BATCH_SIZE * batch_count

                # Log progress
                if batch_count % config.LOG_INTERVAL == 0:
                    avg_loss = epoch_loss / all_batch
                    print(f'Step {current_step}, Epoch {epoch+1}, Batch {batch_idx+1}/{num_batches}, '
                          f'Loss: {loss_val:.8f}, Avg Loss: {avg_loss:.8f}')

                # Save checkpoint
                if current_step % config.SAVE_INTERVAL == 0:
                    save_checkpoint(sess, saver, current_step)

            # End of epoch
            all_batch = config.BATCH_SIZE * batch_count
            avg_epoch_loss = epoch_loss / all_batch if all_batch > 0 else 0
            print(f'Epoch {epoch+1} completed. Average Loss: {avg_epoch_loss:.8f}')

            # Save checkpoint at end of each epoch
            save_checkpoint(sess, saver, current_step)

        print('Training completed!')
        # Final checkpoint
        save_checkpoint(sess, saver, current_step)


# Main entry point for training
if __name__ == '__main__' and mode == 'train':
    # Run training with parsed arguments
    run_training(data_path=data_path, resume=resume_training)

