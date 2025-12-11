#! /usr/bin/env python
# -*- coding: utf-8 -*-
# vim:fenc=utf-8
#
# Copyright © 2019 Pi-Yueh Chuang <pychuang@gwu.edu>
#
# Distributed under terms of the MIT license.

"""An example of using tfp.optimizer.lbfgs_minimize to optimize a TensorFlow model.

This code shows a naive way to wrap a tf.keras.Model and optimize it with the L-BFGS
optimizer from TensorFlow Probability.

Python interpreter version: 3.6.9
TensorFlow version: 2.0.0
TensorFlow Probability version: 0.8.0
NumPy version: 1.17.2
Matplotlib version: 3.1.1
"""
import numpy
import tensorflow as tf
import tensorflow_probability as tfp
from matplotlib import pyplot
import pandas as pd
import numpy as np
from tensorflow import keras
from tensorflow.keras.optimizers.legacy import Adam


def function_factory(model, loss, train_x, train_y):
    """A factory to create a function required by tfp.optimizer.lbfgs_minimize.

    Args:
        model [in]: an instance of `tf.keras.Model` or its subclasses.
        loss [in]: a function with signature loss_value = loss(pred_y, true_y).
        train_x [in]: the input part of training data.
        train_y [in]: the output part of training data.

    Returns:
        A function that has a signature of:
            loss_value, gradients = f(model_parameters).
    """

    # obtain the shapes of all trainable parameters in the model
    shapes = tf.shape_n(model.trainable_variables)
    n_tensors = len(shapes)

    # we'll use tf.dynamic_stitch and tf.dynamic_partition later, so we need to
    # prepare required information first
    count = 0
    idx = [] # stitch indices
    part = [] # partition indices

    for i, shape in enumerate(shapes):
        n = numpy.product(shape)
        idx.append(tf.reshape(tf.range(count, count+n, dtype=tf.int32), shape))
        part.extend([i]*n)
        count += n

    part = tf.constant(part)

    @tf.function
    def assign_new_model_parameters(params_1d):
        """A function updating the model's parameters with a 1D tf.Tensor.

        Args:
            params_1d [in]: a 1D tf.Tensor representing the model's trainable parameters.
        """

        params = tf.dynamic_partition(params_1d, part, n_tensors)
        for i, (shape, param) in enumerate(zip(shapes, params)):
            model.trainable_variables[i].assign(tf.reshape(param, shape))

    # now create a function that will be returned by this factory
    @tf.function
    def f(params_1d):
        """A function that can be used by tfp.optimizer.lbfgs_minimize.

        This function is created by function_factory.

        Args:
           params_1d [in]: a 1D tf.Tensor.

        Returns:
            A scalar loss and the gradients w.r.t. the `params_1d`.
        """

        # use GradientTape so that we can calculate the gradient of loss w.r.t. parameters
        with tf.GradientTape() as tape:
            # update the parameters in the model
            assign_new_model_parameters(params_1d)
            # calculate the loss
            loss_value = loss(model(train_x, training=True), train_y)

        # calculate gradients and convert to 1D tf.Tensor
        grads = tape.gradient(loss_value, model.trainable_variables)
        grads = tf.dynamic_stitch(idx, grads)

        # print out iteration & loss
        f.iter.assign_add(1)
        tf.print("Iter:", f.iter, "loss:", loss_value)

        # store loss value so we can retrieve later
        tf.py_function(f.history.append, inp=[loss_value], Tout=[])

        return loss_value, grads

    # store these information as members so we can use them outside the scope
    f.iter = tf.Variable(0)
    f.idx = idx
    f.part = part
    f.shapes = shapes
    f.assign_new_model_parameters = assign_new_model_parameters
    f.history = []

    return f

# use float64 by default
tf.keras.backend.set_floatx("float64")

# prepare training data
X_train = numpy.load("/home/a11btasa/git_repos/phd_materials/rough_surface_ML_2023/post_processing/deep_learning/X_train.npy")
y_train = numpy.load("/home/a11btasa/git_repos/phd_materials/rough_surface_ML_2023/post_processing/deep_learning/y_train.npy")

X_test = numpy.load("/home/a11btasa/git_repos/phd_materials/rough_surface_ML_2023/post_processing/deep_learning/X_test.npy")
y_test = numpy.load("/home/a11btasa/git_repos/phd_materials/rough_surface_ML_2023/post_processing/deep_learning/y_test.npy")

# prepare prediction model, loss function, and the function passed to L-BFGS solver
model = tf.keras.Sequential(
    [tf.keras.Input(shape=X_test.shape[1:]),
        tf.keras.layers.Dense(64, "tanh"),
        tf.keras.layers.Dense(128, "tanh"),
        tf.keras.layers.Dense(64, "tanh"),
        tf.keras.layers.Dense(1, None)])

loss_fun = tf.keras.losses.MeanSquaredError()

model.compile(loss="mse",
        optimizer=Adam(),
        metrics=[tf.keras.metrics.mean_absolute_percentage_error, tf.keras.metrics.mean_absolute_error])
model.fit(X_train, y_train, epochs=1)

func = function_factory(model, loss_fun, X_train, y_train)

# convert initial model parameters to a 1D tf.Tensor
init_params = tf.dynamic_stitch(func.idx, model.trainable_variables)

# train the model with L-BFGS solver
results = tfp.optimizer.lbfgs_minimize(
    value_and_gradients_function=func, initial_position=init_params, max_iterations=500)

# after training, the final optimized parameters are still in results.position
# so we have to manually put them back to the model
func.assign_new_model_parameters(results.position)

# do some prediction
y_pred = model.predict(X_test)

df = pd.DataFrame(np.hstack((y_pred.reshape(-1,1),y_test.reshape(-1,1))), columns=["total_area_predicted", "total_area"])


df.to_csv("trained_lbfgs.csv")