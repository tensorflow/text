load("@org_tensorflow//tensorflow/lite:build_def.bzl", "tflite_cc_shared_object")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

# [internal] load build_test.bzl
load("@rules_license//rules:license.bzl", "license")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load("//tensorflow_text:tftext.bzl", "if_pywrap", "py_library", "py_tf_text_library")

# Visibility rules
package(
    default_applicable_licenses = [":license"],
    default_visibility = ["//visibility:public"],
)

license(name = "license")

licenses(["notice"])

exports_files(["LICENSE"])

exports_files([
    "python/ops/test_data/fast_sentencepiece.model",
    "python/ops/test_data/phrase.model",
])

####################################
# Public TF.Text library to import #
####################################

# Most TF users will want to add this as their dependency.
alias(
    name = "tensorflow_text",
    actual = ":ops",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "ops_lib",
    visibility = ["//visibility:public"],
    deps = [
        ":boise_offset_converter_cc",
        ":byte_splitter_cc",
        ":constrained_sequence_op_cc",
        ":fast_bert_normalizer_cc",
        ":fast_sentencepiece_tokenizer_cc",
        ":fast_wordpiece_tokenizer_cc",
        ":mst_ops_cc",
        ":ngrams_op_cc",
        ":normalize_ops_cc",
        ":phrase_tokenizer_cc",
        ":regex_split_ops_cc",
        ":sentence_breaking_ops_cc",
        ":sentencepiece_mobile_tokenizer_cc",
        ":sentencepiece_tokenizer_cc",
        ":split_merge_from_logits_tokenizer_cc",
        ":split_merge_tokenizer_cc",
        ":state_based_sentence_breaker_op_cc",
        ":text_similarity_metric_ops_cc",
        ":trimmer_ops_cc",
        ":unicode_script_tokenizer_cc",
        ":utf8_binarize_op_cc",
        ":whitespace_tokenizer_cc",
        ":whitespace_tokenizer_v2_cc",
        ":wordpiece_tokenizer_cc",
    ],
)

tflite_cc_shared_object(
    name = "libtftextops_for_testing.so",
    deps = [":ops_lib"],
)

py_library(
    name = "ops",
    srcs = [
        "__init__.py",
        "python/__init__.py",
        "python/keras/__init__.py",
        "python/keras/layers/__init__.py",
        "python/metrics/__init__.py",
        "python/numpy/__init__.py",
        "python/ops/__init__.py",
        "tools/__init__.py",
    ],
    # TODO: b/459693180 - Opt in the library for lazy imports as this will yield a significant
    # performance gain for some of its users. This is currently not possible as it breaks a number
    # of tests in //third_party/tensorflow_text/.
    lazy_imports = False,
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":bert_tokenizer",
        ":boise_offset_converter",
        ":byte_splitter",
        ":create_feature_bitmask_op",
        ":fast_bert_normalizer",
        ":fast_bert_tokenizer",
        ":fast_sentencepiece_tokenizer",
        ":fast_wordpiece_tokenizer",
        ":greedy_constrained_sequence_op",
        ":hub_module_splitter",
        ":hub_module_tokenizer",
        ":item_selector_ops",
        ":masking_ops",
        ":mst_ops",
        ":ngrams_op",
        ":normalize_ops",
        ":pad_along_dimension_op",
        ":pad_model_inputs_ops",
        ":phrase_tokenizer",
        ":pointer_ops",
        ":regex_split_ops",
        ":segment_combiner_ops",
        ":sentence_breaking_ops",
        ":sentencepiece_mobile_tokenizer",
        ":sentencepiece_tokenizer",
        ":sliding_window_op",
        ":split_merge_from_logits_tokenizer",
        ":split_merge_tokenizer",
        ":splitter",
        ":state_based_sentence_breaker_op",
        ":string_ops",
        ":text_similarity_metric_ops",
        ":todense_layer",
        ":tokenization",
        ":tokenization_layers",
        ":trimmer_ops",
        ":unicode_char_tokenizer",
        ":unicode_script_tokenizer",
        ":utf8_binarize_op",
        ":viterbi_constrained_sequence_op",
        ":viterbi_decode",
        ":whitespace_tokenizer",
        ":whitespace_tokenizer_v2",
        ":wordpiece_tokenizer",
        ":wordshape_ops",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/util:all_util tensorflow dep,
        "//tensorflow_text/core/pybinds:tflite_registrar",
        "//tensorflow_text/tools/wordpiece_vocab",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

# build_test

# This is required for other external users to build tests using these models.
exports_files(
    glob(["python/ops/test_data/**"]),
)

##########################
# Individual tf.text ops #
##########################
# The py libraries are ordered alphabetically and are grouped with their corresponding tests.

py_library(
    name = "bert_tokenizer",
    srcs = ["python/ops/bert_tokenizer.py"],
    strict_deps = False,
    tags = ["ignore_srcs"],
    # copybara: type_checking = False
    deps = [
        ":normalize_ops",
        ":regex_split_ops",
        ":tokenization",
        ":wordpiece_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:monitoring tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
    ],
)

py_test(
    name = "bert_tokenizer_test",
    size = "small",
    timeout = "moderate",
    srcs = ["python/ops/bert_tokenizer_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":bert_tokenizer",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "boise_offset_converter",
    srcs = ["python/ops/boise_offset_converter.py"],
    cc_op_defs = [
        "//tensorflow_text/core/ops:boise_offset_converter_op.cc",
    ],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:boise_offset_converter_kernel",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:ops tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "boise_offset_converter_test",
    size = "medium",
    srcs = ["python/ops/boise_offset_converter_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "byte_splitter",
    srcs = ["python/ops/byte_splitter.py"],
    cc_op_defs = [
        "//tensorflow_text/core/ops:byte_splitter_op.cc",
    ],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:byte_splitter_kernel",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:ops tensorflow dep,
        # python/ops/ragged tensorflow dep,
    ],
)

py_test(
    name = "byte_splitter_test",
    size = "medium",
    srcs = ["python/ops/byte_splitter_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "constrained_sequence_op",
    srcs = [],
    cc_op_defs = ["//tensorflow_text/core/ops:constrained_sequence_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:constrained_sequence_kernel",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops/ragged tensorflow dep,
    ],
)

py_library(
    name = "create_feature_bitmask_op",
    srcs = ["python/ops/create_feature_bitmask_op.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:check_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
    ],
)

py_test(
    name = "create_feature_bitmask_op_test",
    size = "small",
    srcs = ["python/ops/create_feature_bitmask_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":create_feature_bitmask_op",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "fast_bert_normalizer",
    srcs = ["python/ops/fast_bert_normalizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:fast_bert_normalizer_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:fast_bert_normalizer_tf_kernel",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:monitoring tensorflow dep,
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/module tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        "//tensorflow_text/core/pybinds:pywrap_fast_bert_normalizer_model_builder",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_test(
    name = "fast_bert_normalizer_test",
    size = "small",
    srcs = ["python/ops/fast_bert_normalizer_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/compat tensorflow dep,
        # python/data/kernel_tests:test_base tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
        "//tensorflow_text:normalize_ops",
        "//tensorflow_text/core/pybinds:pywrap_fast_bert_normalizer_model_builder",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_library(
    name = "fast_bert_tokenizer",
    srcs = ["python/ops/fast_bert_tokenizer.py"],
    strict_deps = False,
    tags = ["ignore_srcs"],
    # copybara: type_checking = False
    deps = [
        ":fast_bert_normalizer",
        ":fast_wordpiece_tokenizer",
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:monitoring tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        "//tensorflow_text:normalize_ops",
    ],
)

py_test(
    name = "fast_bert_tokenizer_test",
    size = "small",
    timeout = "moderate",
    srcs = ["python/ops/fast_bert_tokenizer_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "fast_sentencepiece_tokenizer",
    srcs = ["python/ops/fast_sentencepiece_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:fast_sentencepiece_ops.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels/sentencepiece:sentencepiece_tokenizer_kernel",
        "//tensorflow_text/core/kernels/sentencepiece:sentencepiece_detokenizer_kernel",
    ],
    deps = [
        "//tensorflow_text/core/pybinds:pywrap_model_converter",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_test(
    name = "fast_sentencepiece_tokenizer_test",
    size = "small",
    timeout = "moderate",
    srcs = ["python/ops/fast_sentencepiece_tokenizer_test.py"],
    data = [
        ":python/ops/test_data/fast_sentencepiece.model",
    ],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":fast_sentencepiece_tokenizer",
        ":tensorflow_text",
        "@pypi//absl_py:pkg",  # absl:app dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/flags dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/logging dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "fast_wordpiece_tokenizer",
    srcs = ["python/ops/fast_wordpiece_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:fast_wordpiece_tokenizer_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:fast_wordpiece_tokenizer_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:monitoring tensorflow dep,
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        "//tensorflow_text/core/pybinds:pywrap_fast_wordpiece_tokenizer_model_builder",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_test(
    name = "fast_wordpiece_tokenizer_test",
    size = "small",
    timeout = "moderate",
    srcs = ["python/ops/fast_wordpiece_tokenizer_test.py"],
    data = [
        ":python/ops/test_data/fast_wordpiece_tokenizer_model.fb",
    ],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/compat tensorflow dep,
        # python/data/kernel_tests:test_base tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "phrase_tokenizer",
    srcs = ["python/ops/phrase_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:phrase_tokenizer_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:phrase_tokenizer_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:monitoring tensorflow dep,
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        "//tensorflow_text/core/pybinds:pywrap_phrase_tokenizer_model_builder",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_test(
    name = "phrase_tokenizer_test",
    size = "small",
    timeout = "moderate",
    srcs = ["python/ops/phrase_tokenizer_test.py"],
    data = [
        ":python/ops/test_data/phrase_tokenizer_model.fb",
    ],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/compat tensorflow dep,
        # python/data/kernel_tests:test_base tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "greedy_constrained_sequence_op",
    srcs = ["python/ops/greedy_constrained_sequence_op.py"],
    cc_op_kernels = [
        ":constrained_sequence_op",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "greedy_constrained_sequence_op_test",
    size = "small",
    srcs = ["python/ops/greedy_constrained_sequence_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":greedy_constrained_sequence_op",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "hub_module_splitter",
    srcs = ["python/ops/hub_module_splitter.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":splitter",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:monitoring tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/saved_model:load tensorflow dep,
    ],
)

py_test(
    name = "hub_module_splitter_test",
    size = "large",
    srcs = ["python/ops/hub_module_splitter_test.py"],
    data = [
        ":test_data_segmenter_hub_module",
    ],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:ops tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:variables tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_library(
    name = "hub_module_tokenizer",
    srcs = ["python/ops/hub_module_tokenizer.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":hub_module_splitter",
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
    ],
)

py_test(
    name = "hub_module_tokenizer_test",
    size = "large",
    srcs = ["python/ops/hub_module_tokenizer_test.py"],
    data = [
        ":test_data_segmenter_hub_module",
    ],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:ops tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:variables tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_library(
    name = "item_selector_ops",
    srcs = ["python/ops/item_selector_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:control_flow_ops tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:map_fn tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:random_ops tensorflow dep,
        # python/ops:sort_ops tensorflow dep,
        # python/ops/ragged:ragged_array_ops tensorflow dep,
        # python/ops/ragged:ragged_batch_gather_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_functional_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_math_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/ops/ragged:ragged_tensor_shape tensorflow dep,
        # python/ops/ragged:ragged_where_op tensorflow dep,
    ],
)

py_test(
    name = "item_selector_ops_test",
    size = "medium",
    srcs = ["python/ops/item_selector_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":item_selector_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "masking_ops",
    srcs = ["python/ops/masking_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:control_flow_assert tensorflow dep,
        # python/ops:map_fn tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:random_ops tensorflow dep,
        # python/ops:sort_ops tensorflow dep,
        # python/ops/ragged:ragged_batch_gather_ops tensorflow dep,
        # python/ops/ragged:ragged_functional_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_math_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/ops/ragged:ragged_where_op tensorflow dep,
    ],
)

py_test(
    name = "masking_ops_test",
    size = "medium",
    srcs = ["python/ops/masking_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":item_selector_ops",
        ":masking_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "mst_ops",
    srcs = ["python/ops/mst_ops.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:mst_ops.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:mst_op_kernels",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:standard_ops tensorflow dep,
    ],
)

py_test(
    name = "mst_ops_test",
    srcs = ["python/ops/mst_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":mst_ops",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "ngrams_op",
    srcs = ["python/ops/ngrams_op.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:ngrams_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:ngrams_kernel",
    ],
    deps = [
        ":sliding_window_op",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:errors tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_functional_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "ngrams_op_test",
    size = "medium",
    srcs = ["python/ops/ngrams_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:constant_op tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "normalize_ops",
    srcs = ["python/ops/normalize_ops.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:normalize_ops.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:normalize_kernels",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "normalize_ops_test",
    size = "small",
    srcs = ["python/ops/normalize_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":normalize_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "pad_along_dimension_op",
    srcs = ["python/ops/pad_along_dimension_op.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "pad_along_dimension_op_test",
    size = "medium",
    srcs = ["python/ops/pad_along_dimension_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":pad_along_dimension_op",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:context tensorflow dep,
        # python/framework:constant_op tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "pad_model_inputs_ops",
    srcs = ["python/ops/pad_model_inputs_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:control_flow_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:tensor_array_ops tensorflow dep,
        # python/ops/ragged:ragged_array_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "pad_model_inputs_ops_test",
    srcs = ["python/ops/pad_model_inputs_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":pad_model_inputs_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "pointer_ops",
    srcs = ["python/ops/pointer_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:check_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_functional_ops tensorflow dep,
        # python/ops/ragged:ragged_gather_ops tensorflow dep,
        # python/ops/ragged:ragged_math_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/ops/ragged:ragged_where_op tensorflow dep,
        # python/ops/ragged:segment_id_ops tensorflow dep,
    ],
)

py_test(
    name = "gather_with_default_op_test",
    srcs = ["python/ops/gather_with_default_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":pointer_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_test(
    name = "span_alignment_op_test",
    srcs = ["python/ops/span_alignment_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":pointer_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_test(
    name = "span_overlaps_op_test",
    srcs = ["python/ops/span_overlaps_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":pointer_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/eager:context tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_test(
    name = "ragged_tensor_to_tensor_test",
    srcs = ["python/ragged/ragged_tensor_to_tensor_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "regex_split_ops",
    srcs = ["python/ops/regex_split_ops.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:regex_split_ops.cc"],
    cc_op_kernels = ["//tensorflow_text/core/kernels:regex_split_kernels"],
    deps = [
        ":splitter",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "regex_split_ops_test",
    size = "medium",
    srcs = ["python/ops/regex_split_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":regex_split_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:test_lib tensorflow dep,
    ],
)

py_library(
    name = "segment_combiner_ops",
    srcs = ["python/ops/segment_combiner_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
    ],
)

py_test(
    name = "segment_combiner_ops_test",
    srcs = ["python/ops/segment_combiner_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":segment_combiner_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "sentence_breaking_ops",
    srcs = ["python/ops/sentence_breaking_ops.py"],
    cc_op_defs = [
        "//tensorflow_text/core/ops:sentence_breaking_ops.cc",
    ],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:sentence_breaking_kernels",
    ],
    deps = [
        ":regex_split_ops",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # tf:lib tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/util:deprecation tensorflow dep,
    ],
)

py_test(
    name = "sentence_breaking_ops_test",
    size = "small",
    srcs = ["python/ops/sentence_breaking_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":sentence_breaking_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "sentencepiece_mobile_tokenizer",
    srcs = ["python/mobile/sentencepiece_tokenizer.py"],
    cc_op_defs = ["core/ops/sentencepiece_mobile_ops.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels/mobile/sentencepiece:sentencepiece_tokenizer_op",
        "//tensorflow_text/core/kernels/mobile/sentencepiece:sentencepiece_detokenizer_op",
    ],
    deps = [
        # tensorflow package dep,
        "//tensorflow_text/core/kernels/mobile/sentencepiece/py:model_converter",
    ],
)

py_test(
    name = "sentencepiece_mobile_tokenizer_test",
    srcs = ["python/mobile/sentencepiece_tokenizer_test.py"],
    data = [
        ":python/ops/test_data/sentencepiece_mobile.model",
    ],
    main = "sentencepiece_tokenizer_test.py",
    python_version = "PY3",
    deps = [
        ":sentencepiece_mobile_tokenizer",
        "@absl_py//absl:app",
        "//third_party/py/absl/flags",
        "//third_party/py/absl/logging",
        "@absl_py//absl/testing:parameterized",
        # tensorflow package dep,
        "//third_party/py/tensorflow_text",
        "//tensorflow_text/core/kernels/mobile/sentencepiece/py:pywrap_tflite_registerer",
    ],
)

py_tf_text_library(
    name = "sentencepiece_tokenizer",
    srcs = ["python/ops/sentencepiece_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:sentencepiece_ops.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:sentencepiece_kernels",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
        # python/ops/ragged:ragged_string_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "sentencepiece_tokenizer_test",
    size = "large",
    srcs = ["python/ops/sentencepiece_tokenizer_test.py"],
    data = [
        ":python/ops/test_data/test_oss_model.model",
    ],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":sentencepiece_tokenizer",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_gather_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
        # python/saved_model tensorflow dep,
    ],
)

py_library(
    name = "sliding_window_op",
    srcs = ["python/ops/sliding_window_op.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:errors tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "sliding_window_op_test",
    size = "small",
    srcs = ["python/ops/sliding_window_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":sliding_window_op",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "split_merge_from_logits_tokenizer",
    srcs = ["python/ops/split_merge_from_logits_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:tokenizer_from_logits_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:tokenizer_from_logits_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops/ragged tensorflow dep,
    ],
)

py_test(
    name = "split_merge_from_logits_tokenizer_test",
    size = "small",
    srcs = ["python/ops/split_merge_from_logits_tokenizer_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":split_merge_from_logits_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "split_merge_tokenizer",
    srcs = ["python/ops/split_merge_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:split_merge_tokenize_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:split_merge_tokenize_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops/ragged tensorflow dep,
    ],
)

py_test(
    name = "split_merge_tokenizer_test",
    size = "small",
    srcs = ["python/ops/split_merge_tokenizer_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":split_merge_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "splitter",
    srcs = ["python/ops/splitter.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/module tensorflow dep,
    ],
)

py_tf_text_library(
    name = "state_based_sentence_breaker_op",
    srcs = ["python/ops/state_based_sentence_breaker_op.py"],
    cc_op_defs = [
        "//tensorflow_text/core/ops:sentence_fragmenter_v2_op.cc",
    ],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:sentence_fragmenter_v2_kernel",
    ],
    deps = [
        ":byte_splitter",
        ":sentence_breaking_ops",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # tf:lib tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "state_based_sentence_breaker_op_test",
    size = "medium",
    srcs = ["python/ops/state_based_sentence_breaker_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":state_based_sentence_breaker_op",
        ":tensorflow_text",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_library(
    name = "string_ops",
    srcs = ["python/ops/string_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/ops:string_ops tensorflow dep,
    ],
)

py_test(
    name = "coerce_to_valid_utf8_op_test",
    size = "small",
    srcs = ["python/ops/coerce_to_valid_utf8_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":string_ops",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:test_lib tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "text_similarity_metric_ops",
    srcs = ["python/metrics/text_similarity_metric_ops.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:rouge_l_op.cc"],
    cc_op_kernels = ["//tensorflow_text/core/kernels:rouge_l_kernel"],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "text_similarity_metric_ops_test",
    size = "small",
    srcs = ["python/metrics/text_similarity_metric_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":text_similarity_metric_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "todense_layer",
    srcs = ["python/keras/layers/todense.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
    ],
)

py_test(
    name = "todense_test",
    size = "large",
    srcs = ["python/keras/layers/todense_test.py"],
    shard_count = 2,
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":todense_layer",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:test_lib tensorflow dep,
    ],
)

py_library(
    name = "tokenization",
    srcs = ["python/ops/tokenization.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":splitter",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/module tensorflow dep,
    ],
)

py_library(
    name = "tokenization_layers",
    srcs = ["python/keras/layers/tokenization_layers.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":unicode_script_tokenizer",
        ":whitespace_tokenizer_v2",
        ":wordpiece_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/ops:lookup_ops tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
    ],
)

py_test(
    name = "tokenization_layers_test",
    size = "large",
    srcs = ["python/keras/layers/tokenization_layers_test.py"],
    shard_count = 20,
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tokenization_layers",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "trimmer_ops",
    srcs = ["python/ops/trimmer_ops.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:trimmer_ops.cc"],
    cc_op_kernels = ["//tensorflow_text/core/kernels:round_robin_trimmer_kernel"],
    deps = [
        ":item_selector_ops",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:functional_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:while_loop tensorflow dep,
        # python/ops/ragged:ragged_array_ops tensorflow dep,
        # python/ops/ragged:ragged_map_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "trimmer_ops_test",
    srcs = ["python/ops/trimmer_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        ":trimmer_ops",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

filegroup(
    name = "test_data_segmenter_hub_module",
    srcs = glob([
        "python/ops/test_data/segmenter_hub_module/**",
    ]),
)

py_library(
    name = "unicode_char_tokenizer",
    srcs = ["python/ops/unicode_char_tokenizer.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_string_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "unicode_char_tokenizer_test",
    size = "large",
    srcs = ["python/ops/unicode_char_tokenizer_test.py"],
    shard_count = 5,
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":unicode_char_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "unicode_script_tokenizer",
    srcs = ["python/ops/unicode_script_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:unicode_script_tokenize_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:unicode_script_tokenize_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
        # python/ops/ragged:ragged_string_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "unicode_script_tokenizer_test",
    size = "large",
    srcs = ["python/ops/unicode_script_tokenizer_test.py"],
    shard_count = 5,
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":unicode_script_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_tf_text_library(
    name = "utf8_binarize_op",
    srcs = ["python/ops/utf8_binarize_op.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:utf8_binarize_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:utf8_binarize_kernel",
    ],
    visibility = ["//visibility:private"],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
    ],
)

py_test(
    name = "utf8_binarize_op_test",
    size = "small",
    srcs = ["python/ops/utf8_binarize_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        ":utf8_binarize_op",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:test_lib tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "viterbi_constrained_sequence_op",
    srcs = ["python/ops/viterbi_constrained_sequence_op.py"],
    cc_op_kernels = [
        ":constrained_sequence_op",
    ],
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "viterbi_constrained_sequence_op_test",
    size = "small",
    srcs = ["python/ops/viterbi_constrained_sequence_op_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":viterbi_constrained_sequence_op",
        ":viterbi_decode",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:errors tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "viterbi_decode",
    srcs = ["python/numpy/viterbi_decode.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@pypi//numpy:pkg",
    ],
)

py_test(
    name = "viterbi_decode_test",
    size = "small",
    srcs = ["python/numpy/viterbi_decode_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":viterbi_decode",
        "@pypi//absl_py:pkg",  # absl/testing:absltest dep
        "@pypi//numpy:pkg",
    ],
)

py_tf_text_library(
    name = "whitespace_tokenizer",
    srcs = [],
    cc_op_defs = ["//tensorflow_text/core/ops:whitespace_tokenize_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:whitespace_tokenize_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
        # python/ops/ragged:ragged_string_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_tf_text_library(
    name = "whitespace_tokenizer_v2",
    srcs = ["python/ops/whitespace_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:whitespace_tokenizer_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:whitespace_tokenizer_kernel",
    ],
    deps = [
        ":tokenization",
        ":whitespace_tokenizer",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_conversion_ops tensorflow dep,
        # python/ops/ragged:ragged_string_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
        "//tensorflow_text/core/pybinds:pywrap_whitespace_tokenizer_config_builder",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_test(
    name = "whitespace_tokenizer_test",
    size = "large",
    srcs = ["python/ops/whitespace_tokenizer_test.py"],
    shard_count = 4,
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":tensorflow_text",
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@release_or_nightly//:tf_keras_pkg",
        # python/framework:constant_op tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_tf_text_library(
    name = "wordpiece_tokenizer",
    srcs = ["python/ops/wordpiece_tokenizer.py"],
    cc_op_defs = ["//tensorflow_text/core/ops:wordpiece_op.cc"],
    cc_op_kernels = [
        "//tensorflow_text/core/kernels:wordpiece_kernel",
    ],
    deps = [
        ":tokenization",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/compat tensorflow dep,
        # python/eager:monitoring tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:ops tensorflow dep,
        # python/framework:tensor tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:check_ops tensorflow dep,
        # python/ops:control_flow_assert tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops:sort_ops tensorflow dep,
        # python/ops:string_ops tensorflow dep,
        # python/ops/ragged:ragged_functional_ops tensorflow dep,
        # python/ops/ragged:ragged_string_ops tensorflow dep,
        # python/ops/ragged:ragged_tensor tensorflow dep,
    ],
)

py_test(
    name = "wordpiece_tokenizer_test",
    size = "small",
    srcs = ["python/ops/wordpiece_tokenizer_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":wordpiece_tokenizer",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/compat tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/framework:test_lib tensorflow dep,
        # python/ops:array_ops tensorflow dep,
        # python/ops:lookup_ops tensorflow dep,
        # python/ops:math_ops tensorflow dep,
        # python/ops/ragged:ragged_factory_ops tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

py_library(
    name = "wordshape_ops",
    srcs = ["python/ops/wordshape_ops.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:ops tensorflow dep,
        # python/ops:array_ops_stack tensorflow dep,
        # python/ops:string_ops tensorflow dep,
    ],
)

py_test(
    name = "wordshape_ops_test",
    size = "small",
    srcs = ["python/ops/wordshape_ops_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":wordshape_ops",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:test_lib tensorflow dep,
        # python/platform:client_testlib tensorflow dep,
    ],
)

##############
# Benchmarks #
##############

# To run the benchmarks:
#   bazel run -c opt benchmark_test_name -- --benchmark_filter=.

# The --benchmark_filter flag specifies the list of benchmarks to run using a
# regular expression that is matched against the benchmark methods' name.
# e.g. --benchmark_filter="wordpiece" will run the Wordpiece Tokenizer benchmarks.

py_library(
    name = "profiler_lib",
    strict_deps = False,
    # copybara: type_checking = False
)

py_library(
    name = "benchmark_utils",
    srcs = ["python/benchmarks/benchmark_utils.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        "@pypi//tensorflow_datasets:pkg",
        # python/client:session tensorflow dep,
        # python/data/ops:dataset_ops tensorflow dep,
        # python/eager:context tensorflow dep,
        # python/eager:def_function tensorflow dep,
        # python/framework:dtypes tensorflow dep,
        # python/util:tf_inspect tensorflow dep,
    ],
)

py_test(
    name = "tokenizers_benchmarks",
    size = "medium",
    srcs = ["python/benchmarks/tokenizers_benchmarks.py"],
    data = [
        ":python/benchmarks/test_data/uncased_L-12_H-768_A-12/vocab.txt",
        ":python/ops/test_data/fast_sentencepiece.model",
        ":python/ops/test_data/test_oss_model.model",
        ":test_data_segmenter_hub_module",
    ],
    strict_deps = False,
    tags = [
        "manual",
        "nomsan",  # Depends on uninstrumented binaries that fail with MSan.
    ],
    # copybara: type_checking = False
    deps = [
        ":benchmark_utils",
        ":ops",
        "@pypi//absl_py:pkg",  # absl:app dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/flags dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/framework:dtypes tensorflow dep,
        # python/user_ops:ops tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_test(
    name = "ops_benchmarks",
    size = "medium",
    srcs = ["python/benchmarks/ops_benchmarks.py"],
    strict_deps = False,
    tags = [
        "manual",
        "nomsan",  # Depends on uninstrumented binaries that fail with MSan.
    ],
    # copybara: type_checking = False
    deps = [
        ":benchmark_utils",
        ":ops",
        "@pypi//absl_py:pkg",  # absl:app dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/flags dep
        # copybara:dedup "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/user_ops:ops tensorflow dep,
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)
