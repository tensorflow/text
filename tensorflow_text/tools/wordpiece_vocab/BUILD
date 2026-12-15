load("@xla//third_party/rules_python/python:py_library.bzl", "py_library")
load("@xla//third_party/rules_python/python:py_test.bzl", "py_test")
load("//tensorflow_text:tftext.bzl", "if_pywrap")

licenses(["notice"])

package(
    default_applicable_licenses = ["//tensorflow_text:license"],
    default_visibility = [
        "//tensorflow_text:__subpackages__",
    ],
)

py_library(
    name = "wordpiece_vocab",
    srcs = ["__init__.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":bert_vocab_from_dataset",
        ":wordpiece_tokenizer_learner_lib",
    ],
)

py_library(
    name = "wordpiece_tokenizer_learner_lib",
    srcs = ["wordpiece_tokenizer_learner_lib.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        "@pypi//numpy:pkg",
    ],
)

py_test(
    name = "wordpiece_tokenizer_learner_test",
    srcs = ["wordpiece_tokenizer_learner_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":wordpiece_tokenizer_learner_lib",
        "@pypi//absl_py:pkg",  # absl/testing:parameterized dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
        # python/data/ops:dataset_ops tensorflow dep,
        "//tensorflow_text:ops",
    ] + if_pywrap([
        "//tensorflow_text/core/pybinds:pybinds_library",
    ]),
)

py_library(
    name = "bert_vocab_from_dataset",
    srcs = ["bert_vocab_from_dataset.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":wordpiece_tokenizer_learner_lib",
        "//tensorflow_text:bert_tokenizer",
    ],
)

py_test(
    name = "bert_vocab_from_dataset_test",
    srcs = ["bert_vocab_from_dataset_test.py"],
    strict_deps = False,
    # copybara: type_checking = False
    deps = [
        ":bert_vocab_from_dataset",
        ":wordpiece_tokenizer_learner_lib",
        "@pypi//absl_py:pkg",  # absl/testing:absltest dep
        "@pypi//numpy:pkg",
        "@release_or_nightly//:tensorflow_pkg",  # tensorflow package dep
    ],
)
