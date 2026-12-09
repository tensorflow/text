# coding=utf-8
# Copyright 2026 TF.Text Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# encoding=utf-8
"""Tests for ngram ops."""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import tensorflow as tf
import tensorflow_text as tf_text

from tensorflow.lite.python import interpreter
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import errors
from tensorflow.python.framework import test_util
from tensorflow.python.ops.ragged import ragged_factory_ops
from tensorflow.python.platform import test
from tensorflow.python.framework import load_library
from tensorflow.python.platform import resource_loader
gen_ngrams_op = load_library.load_op_library(resource_loader.get_path_to_datafile('_ngrams_op.so'))
from tensorflow_text.core.pybinds import tflite_registrar
from tensorflow_text.python.ops import ngrams_op


@test_util.run_all_in_graph_and_eager_modes
class NgramsOpTest(test_util.TensorFlowTestCase):

  def testSumReduction(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[3.0, 5.0], [30.0, 50.0]]

    self.assertAllEqual(expected_values, op)

  def testRaggedSumReduction(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0, 4.0],
                                             [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[3.0, 5.0, 7.0], [30.0, 50.0]]

    self.assertAllEqual(expected_values, op)

  def testRaggedSumReductionAxisZero(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0, 4.0],
                                             [10.0, 20.0, 30.0, 40.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=0, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[11.0, 22.0, 33.0, 44.0]]

    self.assertAllEqual(expected_values, op)

  def testMeanReduction(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=1, reduction_type=ngrams_op.Reduction.MEAN)
    expected_values = [[1.5, 2.5], [15.0, 25.0]]

    self.assertAllEqual(expected_values, op)

  def testRaggedMeanReduction(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0, 4.0],
                                             [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-1, reduction_type=ngrams_op.Reduction.MEAN)
    expected_values = [[1.5, 2.5, 3.5], [15.0, 25.0]]

    self.assertAllEqual(expected_values, op)

  def testStringJoinReduction(self):
    test_data = constant_op.constant([[b"a", b"b", b"c"],
                                      [b"dd", b"ee", b"ff"]])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator=b"|")
    expected_values = [[b"a|b", b"b|c"], [b"dd|ee", b"ee|ff"]]

    self.assertAllEqual(expected_values, op)

  def testStringJoinReductionAxisZero(self):
    test_data = constant_op.constant([b"a", b"b", b"c"])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,  # The -1 axis is the zero axis here.
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator=b"|")
    expected_values = [b"a|b", b"b|c"]

    self.assertAllEqual(expected_values, op)

  def testRaggedStringJoinReduction(self):
    test_data = ragged_factory_ops.constant([[b"a", b"b", b"c"],
                                             [b"dd", b"ee"]])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator=b"|")
    expected_values = [[b"a|b", b"b|c"], [b"dd|ee"]]

    self.assertAllEqual(expected_values, op)

  def testReductionWithNegativeAxis(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[3.0, 5.0], [30.0, 50.0]]

    self.assertAllEqual(expected_values, op)

  def testReductionOnInnerAxis(self):
    test_data = constant_op.constant([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]],
                                      [[4.0, 5.0, 6.0], [40.0, 50.0, 60.0]]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-2, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[[11.0, 22.0, 33.0]], [[44.0, 55.0, 66.0]]]

    self.assertAllEqual(expected_values, op)

  def testRaggedReductionOnInnerAxis(self):
    test_data = ragged_factory_ops.constant([[[1.0, 2.0, 3.0, 4.0],
                                              [10.0, 20.0, 30.0, 40.0]],
                                             [[100.0, 200.0], [300.0, 400.0]]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-2, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[[11.0, 22.0, 33.0, 44.0]], [[400.0, 600.0]]]

    self.assertAllEqual(expected_values, op)

  def testReductionOnAxisWithInsufficientValuesReturnsEmptySet(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=4, axis=-1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[], []]

    self.assertAllEqual(expected_values, op)

  def testRaggedReductionOnAxisWithInsufficientValuesReturnsEmptySet(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0],
                                             [10.0, 20.0, 30.0, 40.0]])
    op = ngrams_op.ngrams(
        test_data, width=4, axis=1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[], [100.0]]

    self.assertAllEqual(expected_values, op)

  def testStringJoinReductionFailsWithImproperAxis(self):
    with self.assertRaisesRegex(
        errors.InvalidArgumentError,
        r".*requires that ngrams' 'axis' parameter be -1."):
      _ = ngrams_op.ngrams(
          data=[],
          width=2,
          axis=0,
          reduction_type=ngrams_op.Reduction.STRING_JOIN)

  def testUnspecifiedReductionTypeFails(self):
    with self.assertRaisesRegex(errors.InvalidArgumentError,
                                r"reduction_type must be specified."):
      _ = ngrams_op.ngrams(data=[], width=2, axis=0)

  def testBadReductionTypeFails(self):
    with self.assertRaisesRegex(errors.InvalidArgumentError,
                                r"reduction_type must be a Reduction."):
      _ = ngrams_op.ngrams(data=[], width=2, axis=0, reduction_type="SUM")


class NgramsV2OpTest(test_util.TensorFlowTestCase):

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testSumReduction(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[3.0, 5.0], [30.0, 50.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedSumReduction(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0, 4.0],
                                             [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[3.0, 5.0, 7.0], [30.0, 50.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedSumReductionAxisZero(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0, 4.0],
                                             [10.0, 20.0, 30.0, 40.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=0, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[11.0, 22.0, 33.0, 44.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testMeanReduction(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=1, reduction_type=ngrams_op.Reduction.MEAN)
    expected_values = [[1.5, 2.5], [15.0, 25.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedMeanReduction(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0, 4.0],
                                             [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-1, reduction_type=ngrams_op.Reduction.MEAN)
    expected_values = [[1.5, 2.5, 3.5], [15.0, 25.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testStringJoinReduction(self):
    test_data = constant_op.constant([["a", "b", "c"], ["dd", "ee", "ff"]])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|")
    expected_values = [[b"a|b", b"b|c"], [b"dd|ee", b"ee|ff"]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testStringJoinReductionRank3(self):
    test_data = constant_op.constant([[["a", "b", "c"], ["z", "y", "x"]],
                                      [["dd", "ee", "ff"], ["zz", "yy", "xx"]]])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|")
    expected_values = [[[b"a|b", b"b|c"], [b"z|y", b"y|x"]],
                       [[b"dd|ee", b"ee|ff"], [b"zz|yy", b"yy|xx"]]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testStringJoinReductionAxisZero(self):
    test_data = constant_op.constant(["a", "b", "c"])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,  # The -1 axis is the zero axis here.
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|")
    expected_values = [b"a|b", b"b|c"]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedStringJoinReduction(self):
    test_data = ragged_factory_ops.constant([["a", "b", "c"], ["dd", "ee"]])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|")
    expected_values = [[b"a|b", b"b|c"], [b"dd|ee"]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedDeepStringJoinReduction(self):
    test_data = ragged_factory_ops.constant([[[["a", "b", "c"]],
                                              [["dd", "ee"]]],
                                             [[["f", "g"], ["h", "i", "j"]],
                                              [["k", "l"]]]])
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|")
    expected_values = [[[[b"a|b", b"b|c"]], [[b"dd|ee"]]],
                       [[[b"f|g"], [b"h|i", b"i|j"]], [[b"k|l"]]]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testDoubleRaggedStringJoinReduction(self):
    test_data = tf.constant([["a b c"], ["d e"]])
    t = tf_text.WhitespaceTokenizer()
    test_data = t.tokenize(test_data)
    op = ngrams_op.ngrams(
        test_data,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|")
    expected_values = [[[b"a|b", b"b|c"]], [[b"d|e"]]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testReductionWithNegativeAxis(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[3.0, 5.0], [30.0, 50.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testReductionOnInnerAxis(self):
    test_data = constant_op.constant([[[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]],
                                      [[4.0, 5.0, 6.0], [40.0, 50.0, 60.0]]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-2, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[[11.0, 22.0, 33.0]], [[44.0, 55.0, 66.0]]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedReductionOnInnerAxis(self):
    test_data = ragged_factory_ops.constant([[[1.0, 2.0, 3.0, 4.0],
                                              [10.0, 20.0, 30.0, 40.0]],
                                             [[100.0, 200.0], [300.0, 400.0]]])
    op = ngrams_op.ngrams(
        test_data, width=2, axis=-2, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[[11.0, 22.0, 33.0, 44.0]], [[400.0, 600.0]]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testReductionOnAxisWithInsufficientValuesReturnsEmptySet(self):
    test_data = constant_op.constant([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    op = ngrams_op.ngrams(
        test_data, width=4, axis=-1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[], []]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testRaggedReductionOnAxisWithInsufficientValuesReturnsEmptySet(self):
    test_data = ragged_factory_ops.constant([[1.0, 2.0, 3.0],
                                             [10.0, 20.0, 30.0, 40.0]])
    op = ngrams_op.ngrams(
        test_data, width=4, axis=1, reduction_type=ngrams_op.Reduction.SUM)
    expected_values = [[], [100.0]]

    self.assertAllEqual(expected_values, op)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testStringJoinReductionFailsWithImproperAxis(self):
    with self.assertRaisesRegex(
        errors.InvalidArgumentError,
        r".*requires that ngrams' 'axis' parameter be -1."):
      _ = ngrams_op.ngrams(
          data=[],
          width=2,
          axis=0,
          reduction_type=ngrams_op.Reduction.STRING_JOIN)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testUnspecifiedReductionTypeFails(self):
    with self.assertRaisesRegex(errors.InvalidArgumentError,
                                r"reduction_type must be specified."):
      _ = ngrams_op.ngrams(data=[], width=2, axis=0)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testBadReductionTypeFails(self):
    with self.assertRaisesRegex(errors.InvalidArgumentError,
                                r"reduction_type must be a Reduction."):
      _ = ngrams_op.ngrams(data=[], width=2, axis=0, reduction_type="SUM")

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testTfLite(self):
    """Checks TFLite conversion and inference."""

    class NgramModel(tf.keras.Model):

      def call(self, input_tensor, **kwargs):
        return ngrams_op.ngrams(input_tensor, width=2, axis=-1,
                                reduction_type=ngrams_op.Reduction.STRING_JOIN,
                                string_separator="|")

    # Test input data.
    input_data = np.array(["a", "b", "c"])

    # Define a Keras model.
    model = NgramModel()
    # Do TF.Text inference.
    tf_result = model(tf.constant(input_data))

    # Convert to TFLite.
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops = True
    tflite_model = converter.convert()

    # Do TFLite inference.
    op = tflite_registrar.AddNgramsStringJoin
    interp = interpreter.InterpreterWithCustomOps(
        model_content=tflite_model,
        custom_op_registerers=[op])
    input_details = interp.get_input_details()
    interp.resize_tensor_input(input_details[0]["index"], tf.shape(input_data))
    interp.allocate_tensors()
    interp.set_tensor(input_details[0]["index"], input_data)
    interp.invoke()
    output_details = interp.get_output_details()
    tflite_result = interp.get_tensor(output_details[0]["index"])

    # Assert the results are identical.
    self.assertAllEqual(tflite_result, tf_result)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testTfLiteRagged(self):
    """Checks TFLite conversion and inference."""

    class NgramModel(tf.keras.Model):

      def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tokenizer = tf_text.WhitespaceTokenizer()

      @tf.function(input_signature=[
          tf.TensorSpec(shape=[1], dtype=tf.string, name="input")
      ])
      def call(self, input_tensor):
        input_tensor = self.tokenizer.tokenize(input_tensor)
        x = ngrams_op.ngrams(input_tensor, width=2, axis=-1,
                             reduction_type=ngrams_op.Reduction.STRING_JOIN,
                             string_separator="|")
        return {"result": x.flat_values}

    # Test input data.
    input_data = np.array(["foo bar"])

    # Define a Keras model.
    model = NgramModel()
    # Do TF.Text inference.
    tf_result = model(tf.constant(input_data))["result"]
    print(tf_result.shape)

    # Convert to TFLite.
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops = True
    tflite_model = converter.convert()

    # Do TFLite inference.
    interp = interpreter.InterpreterWithCustomOps(
        model_content=tflite_model,
        custom_op_registerers=tf_text.tflite_registrar.SELECT_TFTEXT_OPS)
    print(interp.get_signature_list())
    tn = interp.get_signature_runner("serving_default")
    output = tn(input=input_data)
    if tf.executing_eagerly():
      tflite_result = output["result"]
    else:
      tflite_result = output["output_1"]

    # Assert the results are identical.
    self.assertAllEqual(tflite_result, tf_result)

  def testInvalidRowSplits(self):
    # Non-monotonic row splits.
    with self.assertRaisesRegex(
        (errors.InvalidArgumentError, ValueError),
        r"input_row_splits must be monotonically increasing",
    ):
      self.evaluate(
          gen_ngrams_op.tf_text_ngrams_string_join(
              input_values=[b"a", b"b", b"c"],
              input_row_splits=[[0, 3, 1]],
              width=2,
              axis=-1,
              string_separator=" ",
          )
      )
    # Out-of-bounds row splits.
    with self.assertRaisesRegex(
        (errors.InvalidArgumentError, ValueError),
        r"input_row_splits exceeds input_values size",
    ):
      self.evaluate(
          gen_ngrams_op.tf_text_ngrams_string_join(
              input_values=[b"a", b"b", b"c"],
              input_row_splits=[[0, 100]],
              width=2,
              axis=-1,
              string_separator=" ",
          )
      )
    # Negative initial row split.
    with self.assertRaisesRegex(
        (errors.InvalidArgumentError, ValueError),
        r"input_row_splits must be non-negative",
    ):
      self.evaluate(
          gen_ngrams_op.tf_text_ngrams_string_join(
              input_values=[b"a", b"b", b"c"],
              input_row_splits=[[-1, 1]],
              width=2,
              axis=-1,
              string_separator=" ",
          )
      )
    # Empty row splits.
    with self.assertRaisesRegex(
        (errors.InvalidArgumentError, ValueError),
        r"input_row_splits must not be empty",
    ):
      self.evaluate(
          gen_ngrams_op.tf_text_ngrams_string_join(
              input_values=[b"a", b"b", b"c"],
              input_row_splits=[constant_op.constant([], dtype=tf.int64)],
              width=2,
              axis=-1,
              string_separator=" ",
          )
      )

  def _convert_dense_tflite_model(
      self, sample_input: np.ndarray, width: int = 2
  ) -> interpreter.InterpreterWithCustomOps:
    class _NgramModel(tf.keras.Model):

      def call(self, input_tensor: tf.Tensor) -> tf.Tensor:
        return ngrams_op.ngrams(
            input_tensor,
            width=width,
            axis=-1,
            reduction_type=ngrams_op.Reduction.STRING_JOIN,
            string_separator="|",
        )

    model = _NgramModel()
    _ = model(tf.constant(sample_input))
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    converter.allow_custom_ops = True
    tflite_model = converter.convert()
    return interpreter.InterpreterWithCustomOps(
        model_content=tflite_model,
        custom_op_registerers=[tflite_registrar.AddNgramsStringJoin],
    )

  @test_util.run_in_graph_and_eager_modes
  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testDenseEmptyDimsViaNgrams(self):
    cases = (
        ([0], 1, (0,)),
        ([0], 2, (0,)),
        ([2, 0], 2, (2, 0)),
        ([0, 3], 2, (0, 2)),
        ([0, 0], 2, (0, 0)),
    )
    for shape, width, expected_shape in cases:
      with self.subTest(shape=shape, width=width):
        empty = tf.reshape(constant_op.constant([], dtype=tf.string), shape)
        output = ngrams_op.ngrams(
            empty,
            width=width,
            axis=-1,
            reduction_type=ngrams_op.Reduction.STRING_JOIN,
            string_separator="|",
        )
        result = self.evaluate(output)
        self.assertEqual(result.shape, expected_shape)
        self.assertEqual(result.size, 0)

  @test_util.run_in_graph_and_eager_modes
  def testDenseEmptyDimsRawOp(self):
    cases = (
        ([0], 1, (0,)),
        ([0], 2, (0,)),
        ([2, 0], 2, (2, 0)),
        ([0, 3], 2, (0, 2)),
        ([0, 0], 2, (0, 0)),
    )
    for shape, width, expected_shape in cases:
      with self.subTest(shape=shape, width=width):
        empty = tf.reshape(constant_op.constant([], dtype=tf.string), shape)
        vals, splits = gen_ngrams_op.tf_text_ngrams_string_join(
            input_values=empty,
            input_row_splits=[],
            width=width,
            axis=-1,
            string_separator="|",
        )
        result = self.evaluate(vals)
        self.assertEqual(result.shape, expected_shape)
        self.assertEqual(result.size, 0)
        self.assertEmpty(splits)

  @test_util.run_in_graph_and_eager_modes
  def testDenseEmptyDimsDynamicShape(self):
    cases = (
        ([0], [None], (0,)),
        ([2, 0], [None, None], (2, 0)),
        ([0, 3], [None, None], (0, 2)),
        ([0, 0], [None, None], (0, 0)),
    )
    for shape, placeholder_shape, expected_shape in cases:
      with self.subTest(shape=shape):
        empty = tf.reshape(constant_op.constant([], dtype=tf.string), shape)
        dynamic_input = tf.compat.v1.placeholder_with_default(
            empty, shape=placeholder_shape
        )
        vals, splits = gen_ngrams_op.tf_text_ngrams_string_join(
            input_values=dynamic_input,
            input_row_splits=[],
            width=2,
            axis=-1,
            string_separator="|",
        )
        result = self.evaluate(vals)
        self.assertEqual(result.shape, expected_shape)
        self.assertEqual(result.size, 0)
        self.assertEmpty(splits)

  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testTfLiteDenseEmptyDims(self):
    for width in (1, 2):
      with self.subTest(shape=(0,), width=width):
        interp = self._convert_dense_tflite_model(
            np.array(["a", "b", "c"]), width=width
        )
        input_idx = interp.get_input_details()[0]["index"]
        interp.resize_tensor_input(input_idx, [0])
        interp.allocate_tensors()
        interp.set_tensor(input_idx, np.empty((0,), dtype=np.bytes_))
        interp.invoke()
        output_idx = interp.get_output_details()[0]["index"]
        result = interp.get_tensor(output_idx)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.size, 0)

    interp_2d = self._convert_dense_tflite_model(
        np.array([["a", "b", "c"]]), width=2
    )
    input_idx = interp_2d.get_input_details()[0]["index"]
    for shape, expected_shape in (
        ([2, 0], (2, 0)),
        ([0, 3], (0, 2)),
        ([0, 0], (0, 0)),
    ):
      with self.subTest(shape=shape):
        interp_2d.resize_tensor_input(input_idx, shape)
        interp_2d.allocate_tensors()
        interp_2d.set_tensor(input_idx, np.empty(shape, dtype=np.bytes_))
        interp_2d.invoke()
        output_idx = interp_2d.get_output_details()[0]["index"]
        result = interp_2d.get_tensor(output_idx)
        self.assertEqual(result.shape, expected_shape)
        self.assertEqual(result.size, 0)

  @test_util.run_in_graph_and_eager_modes
  def testDenseValidWidthBoundaries(self):
    vals, splits = gen_ngrams_op.tf_text_ngrams_string_join(
        input_values=[b"a", b"b"],
        input_row_splits=[],
        width=1,
        axis=-1,
        string_separator="|",
    )
    self.assertAllEqual(self.evaluate(vals), [b"a", b"b"])
    self.assertEmpty(splits)

    large_widths = (
        (1 << 32) - 1000000000,
        0x80000000,
        (1 << 63) - 1,
    )
    for width in large_widths:
      with self.subTest(width=width):
        vals, splits = gen_ngrams_op.tf_text_ngrams_string_join(
            input_values=[b"a", b"b", b"c"],
            input_row_splits=[],
            width=width,
            axis=-1,
            string_separator=" ",
        )
        result = self.evaluate(vals)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.size, 0)
        self.assertEmpty(splits)

  @test_util.run_in_graph_and_eager_modes
  def testDenseInvalidWidthRejected(self):
    for width in (0, -1, -(1 << 63)):
      with self.subTest(width=width):
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"width must be > 0",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=[b"a", b"b", b"c"],
                  input_row_splits=[],
                  width=width,
                  axis=-1,
                  string_separator=" ",
              )
          )

  @test_util.run_in_graph_and_eager_modes
  def testDenseScalarRejected(self):
    static_scalar = constant_op.constant(b"a")
    dynamic_scalar = tf.compat.v1.placeholder_with_default(
        static_scalar, shape=None
    )
    for label, tensor in (
        ("static", static_scalar),
        ("dynamic", dynamic_scalar),
    ):
      with self.subTest(label=label):
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"input_values must have rank >= 1",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=tensor,
                  input_row_splits=[],
                  width=1,
                  axis=-1,
                  string_separator=" ",
              )
          )

  @test_util.run_in_graph_and_eager_modes
  def testRaggedValidWidthBoundaries(self):
    vals, splits = gen_ngrams_op.tf_text_ngrams_string_join(
        input_values=[b"a", b"b"],
        input_row_splits=[constant_op.constant([0, 2], dtype=tf.int64)],
        width=1,
        axis=-1,
        string_separator="|",
    )
    self.assertAllEqual(self.evaluate(vals), [b"a", b"b"])
    self.assertLen(splits, 1)
    self.assertAllEqual(self.evaluate(splits[0]), [0, 2])

    large_widths = (
        (1 << 32) - 1000000000,
        0x80000000,
        (1 << 63) - 1,
    )
    for width in large_widths:
      with self.subTest(width=width):
        vals, splits = gen_ngrams_op.tf_text_ngrams_string_join(
            input_values=[b"a", b"b", b"c"],
            input_row_splits=[constant_op.constant([0, 2, 3], dtype=tf.int64)],
            width=width,
            axis=-1,
            string_separator=" ",
        )
        result = self.evaluate(vals)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.size, 0)
        self.assertLen(splits, 1)
        self.assertAllEqual(self.evaluate(splits[0]), [0, 0, 0])

  @test_util.run_in_graph_and_eager_modes
  def testRaggedInvalidWidthRejected(self):
    for width in (0, -1, -(1 << 63)):
      with self.subTest(width=width):
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"width must be > 0",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=[b"a", b"b", b"c"],
                  input_row_splits=[
                      constant_op.constant([0, 3], dtype=tf.int64)
                  ],
                  width=width,
                  axis=-1,
                  string_separator=" ",
              )
          )

  @test_util.run_in_graph_and_eager_modes
  @test_util.with_forward_compatibility_horizons([2022, 11, 30])
  def testValidEmptyRagged(self):
    empty_values = constant_op.constant([], dtype=tf.string)
    for raw_splits in (([0],), ([0, 0],), ([0], [0]), ([0, 1], [0, 0])):
      with self.subTest(raw_splits=raw_splits):
        split_tensors = [
            constant_op.constant(split, dtype=tf.int64) for split in raw_splits
        ]
        vals, out_splits = gen_ngrams_op.tf_text_ngrams_string_join(
            input_values=empty_values,
            input_row_splits=split_tensors,
            width=2,
            axis=-1,
            string_separator=" ",
        )
        result = self.evaluate(vals)
        self.assertEqual(result.shape, (0,))
        self.assertEqual(result.size, 0)
        self.assertLen(out_splits, len(raw_splits))
        for actual, expected in zip(out_splits, raw_splits, strict=True):
          self.assertAllEqual(self.evaluate(actual), expected)

    empty_ragged = ragged_factory_ops.constant(
        [], ragged_rank=1, dtype=tf.string
    )
    high_level = ngrams_op.ngrams(
        empty_ragged,
        width=2,
        axis=-1,
        reduction_type=ngrams_op.Reduction.STRING_JOIN,
        string_separator="|",
    )
    self.assertEqual(self.evaluate(high_level.flat_values).shape, (0,))
    self.assertAllEqual(self.evaluate(high_level.row_splits), [0])

  @test_util.run_in_graph_and_eager_modes
  def testMultiLevelEmptyRowSplitsRejected(self):
    empty_values = constant_op.constant([], dtype=tf.string)
    for raw_splits in (([], [0]), ([0], [])):
      with self.subTest(raw_splits=raw_splits):
        split_tensors = [
            constant_op.constant(split, dtype=tf.int64) for split in raw_splits
        ]
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"input_row_splits must not be empty",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=empty_values,
                  input_row_splits=split_tensors,
                  width=2,
                  axis=-1,
                  string_separator=" ",
              )
          )

  @test_util.run_in_graph_and_eager_modes
  def testRaggedInvalidRanksRejected(self):
    invalid_values = (
        ("0d_values", constant_op.constant(b"a"), [0]),
        ("2d_values", constant_op.constant([[b"a", b"b"]]), [0, 1]),
    )
    for label, values, splits in invalid_values:
      with self.subTest(case=label):
        split_tensor = constant_op.constant(splits, dtype=tf.int64)
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"expected rank == 1 for input_values",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=values,
                  input_row_splits=[split_tensor],
                  width=2,
                  axis=-1,
                  string_separator=" ",
              )
          )

    invalid_splits = (
        ("0d_splits", [constant_op.constant(0, dtype=tf.int64)]),
        ("2d_splits", [constant_op.constant([[0, 2]], dtype=tf.int64)]),
        (
            "2d_outer_splits",
            [
                constant_op.constant([[0, 1]], dtype=tf.int64),
                constant_op.constant([0, 2], dtype=tf.int64),
            ],
        ),
        (
            "2d_inner_splits",
            [
                constant_op.constant([0, 1], dtype=tf.int64),
                constant_op.constant([[0, 2]], dtype=tf.int64),
            ],
        ),
    )
    for label, split_tensors in invalid_splits:
      with self.subTest(case=label):
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"expected rank == 1 for input",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=[b"a", b"b"],
                  input_row_splits=split_tensors,
                  width=2,
                  axis=-1,
                  string_separator=" ",
              )
          )

  @test_util.run_in_graph_and_eager_modes
  def testDenseHugeZeroByteDimsRejected(self):
    for shape in ([0, 2147483648], [0, 4294967295]):
      with self.subTest(shape=shape):
        empty = tf.reshape(
            constant_op.constant([], dtype=tf.string),
            constant_op.constant(shape, dtype=tf.int64),
        )
        with self.assertRaisesRegex(
            (errors.InvalidArgumentError, ValueError),
            r"input_values has negative dimension",
        ):
          self.evaluate(
              gen_ngrams_op.tf_text_ngrams_string_join(
                  input_values=empty,
                  input_row_splits=[],
                  width=2,
                  axis=-1,
                  string_separator=" ",
              )
          )


if __name__ == "__main__":
  test.main()
