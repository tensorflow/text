// Copyright 2026 TF.Text Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/* Copyright 2022 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");

You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <cstdint>
#include <limits>

#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/node_def_util.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/shape_inference_testutil.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {

TEST(NgramsStringJoin, UnknownRank) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(1);
  AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
  AddNodeAttr("width", 1, &op.node_def);

  INFER_OK(op, "?", "?");
}

TEST(NgramsStringJoin, KnownRankUnknownDims) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(1);
  AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
  AddNodeAttr("width", 1, &op.node_def);

  INFER_OK(op, "[1,?]", "[1,?]");
}

TEST(NgramsStringJoin, LastDimWidth) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(1);
  AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
  AddNodeAttr("width", 3, &op.node_def);

  INFER_OK(op, "[?,5]", "[?,3]");
}

TEST(NgramsStringJoin, LastDimWidthClampZero) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(1);
  AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
  AddNodeAttr("width", 3, &op.node_def);

  INFER_OK(op, "[?,1]", "[?,0]");
}

TEST(NgramsStringJoin, DenseEmptyDims) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(1);
  AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
  AddNodeAttr("width", 2, &op.node_def);

  INFER_OK(op, "[0]", "[0]");
  INFER_OK(op, "[2,0]", "[2,0]");
  INFER_OK(op, "[0,3]", "[0,2]");
}

TEST(NgramsStringJoin, DenseLargeWidthDoesNotTruncate) {
  {
    ShapeInferenceTestOp op("TFText>NgramsStringJoin");
    op.input_tensors.resize(1);
    AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
    AddNodeAttr("width", static_cast<int64_t>((1LL << 32) - 1), &op.node_def);

    INFER_OK(op, "[2,5]", "[2,0]");
  }
  {
    ShapeInferenceTestOp op("TFText>NgramsStringJoin");
    op.input_tensors.resize(1);
    AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
    AddNodeAttr("width", std::numeric_limits<int64_t>::max(), &op.node_def);

    INFER_OK(op, "[2,5]", "[2,0]");
  }
}

TEST(NgramsStringJoin, DenseScalarRejected) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(1);
  AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
  AddNodeAttr("width", 1, &op.node_def);

  INFER_ERROR("input_values must have rank >= 1", op, "[]");
}

TEST(NgramsStringJoin, DenseNonPositiveWidthRejected) {
  for (int64_t bad_width :
       {int64_t{0}, int64_t{-1}, std::numeric_limits<int64_t>::min()}) {
    ShapeInferenceTestOp op("TFText>NgramsStringJoin");
    op.input_tensors.resize(1);
    AddNodeAttr("RAGGED_RANK", 0, &op.node_def);
    AddNodeAttr("width", bad_width, &op.node_def);

    INFER_ERROR("width must be > 0", op, "[3]");
  }
}

TEST(NgramsStringJoin, RaggedNonPositiveWidthRejected) {
  for (int64_t bad_width :
       {int64_t{0}, int64_t{-1}, std::numeric_limits<int64_t>::min()}) {
    ShapeInferenceTestOp op("TFText>NgramsStringJoin");
    op.input_tensors.resize(2);
    AddNodeAttr("RAGGED_RANK", 1, &op.node_def);
    AddNodeAttr("width", bad_width, &op.node_def);

    INFER_ERROR("width must be > 0", op, "[3];[2]");
  }
}

TEST(NgramsStringJoin, RaggedUnknownValuesRankAllowed) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(2);
  AddNodeAttr("RAGGED_RANK", 1, &op.node_def);
  AddNodeAttr("width", 2, &op.node_def);

  INFER_OK(op, "?;[?]", "?;[?]");
  INFER_OK(op, "[3];[2]", "[?];[2]");
}

TEST(NgramsStringJoin, RaggedInvalidRanksRejected) {
  ShapeInferenceTestOp op("TFText>NgramsStringJoin");
  op.input_tensors.resize(2);
  AddNodeAttr("RAGGED_RANK", 1, &op.node_def);
  AddNodeAttr("width", 2, &op.node_def);

  INFER_ERROR("expected rank == 1 for input_values", op, "[];[2]");
  INFER_ERROR("expected rank == 1 for input_values", op, "[2,3];[2]");
  INFER_ERROR("expected rank == 1 for input index: 1", op, "[3];[2,2]");
}

}  // end namespace tensorflow
