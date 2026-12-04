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

/* Copyright 2021 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_TEXT_CORE_KERNELS_NGRAMS_KERNEL_TEMPLATE_H_
#define TENSORFLOW_TEXT_CORE_KERNELS_NGRAMS_KERNEL_TEMPLATE_H_

#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "tensorflow/core/platform/tstring.h"
#include "tensorflow/lite/kernels/shim/op_kernel.h"
#include "tensorflow/lite/kernels/shim/status_macros.h"
#include "tensorflow/lite/kernels/shim/tensor_view.h"

namespace tensorflow {
namespace text {

// text.ngrams op kernel. See `kDoc` for more info.
template <tflite::shim::Runtime Rt>
class NgramsStringJoin : public tflite::shim::OpKernelShim<NgramsStringJoin,
                                                           Rt> {
 protected:
  using Shape = tflite::shim::Shape;

 public:
  using typename tflite::shim::OpKernelShim<NgramsStringJoin,
                                            Rt>::InitContext;
  using typename tflite::shim::OpKernelShim<NgramsStringJoin,
                                            Rt>::InvokeContext;
  using typename tflite::shim::OpKernelShim<NgramsStringJoin,
                                            Rt>::ShapeInferenceContext;

  NgramsStringJoin() = default;
  static constexpr char kOpName[] = "TFText>NgramsStringJoin";
  static constexpr char kDoc[] = R"doc(
    Create a tensor of n-grams based on the string input data.

    Args:
      input_values: A string tensor, or a ragged string tensor (a 1D string value
          tensor and one or more 1D int64 row_split tensors).
      row_splits: List of integer tensors representing the splits of the
          input_values
      width:             scalar integer
          The width of the ngram window.
      axis:              scalar integer
          The axis to create ngrams along.  Currently, it must be -1.
      string_separator:  scalar string
          The separator string used to join tokens together.

    Returns:
      output_values: A string tensor that matches the rank of 'data'.  Will be a
          ragged tensor if 'data' is a ragged tensor.
      output_row_splits: Splits of above.
    )doc";

  static const char* OpName() { return kOpName; }
  static const char* Doc() { return kDoc; }

  // Attributes declaration
  static std::vector<std::string> Attrs() {
    return {"width: int",
            "axis: int",
            "string_separator: string",
            "RAGGED_RANK: int >= 0",
            "Tsplits: {int64} = DT_INT64"};
  }
  // Input tensors declaration
  static std::vector<std::string> Inputs() {
    return {"input_values: string", "input_row_splits: RAGGED_RANK * Tsplits"};
  }
  // Output tensors declaration
  static std::vector<std::string> Outputs() {
    return {"output_values: string",
            "output_row_splits: RAGGED_RANK * Tsplits"};
  }

  // Initializes the op
  absl::Status Init(InitContext* ctx) {
    init_status_ = [&]() -> absl::Status {
      int64_t axis;
      SH_RETURN_IF_ERROR(ctx->GetAttr("axis", &axis));
      if (axis != -1) {
        return absl::InternalError(absl::StrCat("axis != -1: ", axis));
      }
      int64_t width;
      SH_RETURN_IF_ERROR(ctx->GetAttr("width", &width));
      if (width <= 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("width must be > 0, got: ", width));
      }
      absl::string_view string_separator;
      SH_RETURN_IF_ERROR(ctx->GetAttr("string_separator", &string_separator));
      width_ = width;
      string_separator_ = std::string(string_separator);
      return absl::OkStatus();
    }();
    return init_status_;
  }

  // Shape inference
  static absl::Status ShapeInference(ShapeInferenceContext* ctx) {
    if (ctx->NumInputs() < 1 || ctx->NumInputs() != ctx->NumOutputs()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected equal input and output counts >= 1, got ",
                       ctx->NumInputs(), " and ", ctx->NumOutputs()));
    }
    int64_t width;
    SH_RETURN_IF_ERROR(ctx->GetAttr("width", &width));
    if (width <= 0) {
      return absl::InvalidArgumentError(
          absl::StrCat("width must be > 0, got: ", width));
    }
    if (ctx->NumOutputs() == 1) {
      // Tensor Output
      SH_ASSIGN_OR_RETURN(const auto input_shape, ctx->GetInputShape(kValues));
      if (input_shape.Rank() == 0) {
        return absl::InvalidArgumentError("input_values must have rank >= 1.");
      }
      if (input_shape.has_value()) {
        for (const int dim : *input_shape) {
          if (dim < 0 && dim != Shape::kUnknownDim) {
            return absl::InvalidArgumentError(
                absl::StrCat("input_values has negative dimension: ", dim));
          }
        }
      }
      SH_RETURN_IF_ERROR(ctx->SetOutputShape(
          kValues, OutputValuesTensorShape(input_shape, width)));
    } else {
      // RaggedTensor Output
      SH_ASSIGN_OR_RETURN(const auto input_shape, ctx->GetInputShape(kValues));
      if (input_shape.Rank() != Shape::kUnknownRank &&
          input_shape.Rank() != 1) {
        return absl::InvalidArgumentError(absl::StrCat(
            "expected rank == 1 for input_values, got: ", input_shape.Rank()));
      }
      Shape output_shape(input_shape);
      if (output_shape.has_value()) {
        const int dim = (*output_shape)[0];
        if (dim < 0 && dim != Shape::kUnknownDim) {
          return absl::InvalidArgumentError(
              absl::StrCat("input_values has negative dimension: ", dim));
        }
        (*output_shape)[0] = Shape::kUnknownDim;
      }
      SH_RETURN_IF_ERROR(ctx->SetOutputShape(kValues, output_shape));

      // The row_splits tensors maintain their shape, because only the
      // innermost dimension will change.
      for (int i = kRowSplitsStart; i < ctx->NumOutputs(); ++i) {
        SH_ASSIGN_OR_RETURN(const Shape input_row_splits_shape,
                            ctx->GetInputShape(i));
        if (input_row_splits_shape.Rank() != 1) {
          return absl::InvalidArgumentError(
              absl::StrCat("expected rank == 1 for input index: ", i));
        }
        const int dim = (*input_row_splits_shape)[0];
        if (dim < 0 && dim != Shape::kUnknownDim) {
          return absl::InvalidArgumentError(
              absl::StrCat("input_row_splits has negative dimension: ", dim));
        }
        SH_RETURN_IF_ERROR(ctx->SetOutputShape(i, input_row_splits_shape));
      }
    }
    return absl::OkStatus();
  }

  // Runs the operation
  absl::Status Invoke(InvokeContext* ctx) {
    SH_RETURN_IF_ERROR(init_status_);
    if (ctx->NumInputs() < 1 || ctx->NumInputs() != ctx->NumOutputs()) {
      return absl::InvalidArgumentError(
          absl::StrCat("Expected equal input and output counts >= 1, got ",
                       ctx->NumInputs(), " and ", ctx->NumOutputs()));
    }
    using Tsplits = int64_t;
    // Storage for the dummy input and output row_splits used in the tensor
    // case.
    std::vector<Tsplits> tensor_input_row_splits;
    std::vector<Tsplits> tensor_output_row_splits;

    const Tsplits* input_row_splits;
    Tsplits* output_row_splits;
    size_t n_row_splits = 0;

    SH_ASSIGN_OR_RETURN(const auto input_values, ctx->GetInput(kValues));
    const Shape input_values_shape(input_values->Shape());
    size_t num_input_values = 1;
    bool has_zero_dim = false;
    for (const int dim : *input_values_shape) {
      if (dim < 0) {
        return absl::InvalidArgumentError(
            absl::StrCat("input_values has negative dimension: ", dim));
      }
      if (dim == 0) has_zero_dim = true;
    }
    if (has_zero_dim) {
      num_input_values = 0;
    } else {
      for (const int dim : *input_values_shape) {
        const size_t udim = static_cast<size_t>(dim);
        if (num_input_values > std::numeric_limits<size_t>::max() / udim) {
          return absl::InvalidArgumentError("input_values size overflow.");
        }
        num_input_values *= udim;
      }
    }
    // TfTensorView::Data<T>() uses TotalBytes() / sizeof(T), which over-counts
    // for tstring tensors because TotalBytes() includes string heap payloads.
    const auto raw_input_values =
        input_values->template Data<tensorflow::tstring>();
    if (raw_input_values.size() < num_input_values) {
      return absl::InvalidArgumentError(
          "input_values buffer smaller than tensor shape.");
    }
    const auto input_values_data =
        raw_input_values.subspan(0, num_input_values);

    // Tensor output
    if (ctx->NumOutputs() == 1) {
      if (input_values_shape.Rank() < 1) {
        return absl::InvalidArgumentError("input_values must have rank >= 1.");
      }
      // Generate mock input and output innermost row_splits.
      const size_t total_tokens = input_values_data.size();
      const size_t tokens_per_element = static_cast<size_t>(
          input_values_shape->at(input_values_shape->size() - 1));
      if (total_tokens == 0 || tokens_per_element == 0) {
        tensor_input_row_splits.push_back(0);
        tensor_output_row_splits.resize(1);
      } else {
        const size_t num_elements = total_tokens / tokens_per_element;
        tensor_output_row_splits.resize(num_elements + 1);
        tensor_input_row_splits.reserve(num_elements + 1);
        for (size_t e = 0; e <= num_elements; ++e) {
          tensor_input_row_splits.push_back(
              static_cast<Tsplits>(e * tokens_per_element));
        }
      }
      input_row_splits = tensor_input_row_splits.data();
      output_row_splits = tensor_output_row_splits.data();
      n_row_splits = tensor_input_row_splits.size();
    } else {
      // RaggedTensor output
      if (input_values_shape.Rank() != 1) {
        return absl::InvalidArgumentError(
            absl::StrCat("expected rank == 1 for input_values, got: ",
                         input_values_shape.Rank()));
      }
      int index = 0;
      const int num_row_splits = ctx->NumInputs() - kRowSplitsStart;
      auto validate_splits = [](absl::Span<const Tsplits> splits,
                                size_t max_val) -> absl::Status {
        if (splits.empty()) {
          return absl::InvalidArgumentError(
              "input_row_splits must not be empty.");
        }
        if (splits[0] < 0) {
          return absl::InvalidArgumentError(
              "input_row_splits must be non-negative.");
        }
        for (size_t i = 0; i + 1 < splits.size(); ++i) {
          if (splits[i + 1] < splits[i]) {
            return absl::InvalidArgumentError(
                "input_row_splits must be monotonically increasing.");
          }
        }
        if (static_cast<uint64_t>(splits.back()) >
            static_cast<uint64_t>(max_val)) {
          return absl::InvalidArgumentError(
              "input_row_splits exceeds input_values size.");
        }
        return absl::OkStatus();
      };
      // Copy all input splits except for innermost into output splits.
      while (index < num_row_splits - 1) {
        SH_ASSIGN_OR_RETURN(const auto input_tensor_row_splits,
                            ctx->GetInput(kRowSplitsStart + index));
        SH_ASSIGN_OR_RETURN(const auto next_tensor_row_splits,
                            ctx->GetInput(kRowSplitsStart + index + 1));
        if (input_tensor_row_splits->Shape().size() != 1 ||
            next_tensor_row_splits->Shape().size() != 1) {
          return absl::InvalidArgumentError(
              "expected rank == 1 for input_row_splits.");
        }
        if (input_tensor_row_splits->Shape()[0] < 0 ||
            next_tensor_row_splits->Shape()[0] < 0) {
          return absl::InvalidArgumentError(
              "input_row_splits has negative dimension.");
        }
        const auto input_buffer =
            input_tensor_row_splits->template Data<Tsplits>();
        const auto next_buffer =
            next_tensor_row_splits->template Data<Tsplits>();
        if (next_buffer.empty()) {
          return absl::InvalidArgumentError(
              "input_row_splits must not be empty.");
        }
        SH_RETURN_IF_ERROR(
            validate_splits(input_buffer, next_buffer.size() - 1));
        SH_ASSIGN_OR_RETURN(
            const auto output_tensor_row_splits,
            ctx->GetOutput(kRowSplitsStart + index,
                           Shape(input_tensor_row_splits->Shape())));
        const auto output_buffer =
            output_tensor_row_splits->template Data<Tsplits>();
        if (output_buffer.size() != input_buffer.size()) {
          return absl::InternalError("output_row_splits buffer size mismatch.");
        }
        std::memcpy(output_buffer.data(), input_buffer.data(),
                    input_buffer.size() * sizeof(Tsplits));
        ++index;
      }
      // Set row splits variables to the innermost
      SH_ASSIGN_OR_RETURN(const auto input_tensor_row_splits,
                          ctx->GetInput(kRowSplitsStart + index));
      if (input_tensor_row_splits->Shape().size() != 1) {
        return absl::InvalidArgumentError(
            "expected rank == 1 for input_row_splits.");
      }
      if (input_tensor_row_splits->Shape()[0] < 0) {
        return absl::InvalidArgumentError(
            "input_row_splits has negative dimension.");
      }
      const auto input_splits_data =
          input_tensor_row_splits->template Data<Tsplits>();
      SH_RETURN_IF_ERROR(
          validate_splits(input_splits_data, input_values_data.size()));
      input_row_splits = input_splits_data.data();
      n_row_splits = input_splits_data.size();

      SH_ASSIGN_OR_RETURN(
          const auto output_tensor_row_splits,
          ctx->GetOutput(kRowSplitsStart + index,
                         Shape(input_tensor_row_splits->Shape())));
      const auto output_splits_data =
          output_tensor_row_splits->template Data<Tsplits>();
      if (output_splits_data.size() != input_splits_data.size()) {
        return absl::InternalError("output_row_splits buffer size mismatch.");
      }
      output_row_splits = output_splits_data.data();
    }

    // Create ngrams by looping through the innermost input splits.
    std::vector<std::string> buffer;
    for (size_t i = 0; i + 1 < n_row_splits; ++i) {
      // Set output splits using current number of created output values.
      output_row_splits[i] = buffer.size();
      std::vector<tensorflow::tstring> tokens;
      for (Tsplits j = input_row_splits[i]; j < input_row_splits[i + 1]; ++j) {
        tokens.emplace_back(input_values_data[j]);
        if (tokens.size() < static_cast<uint64_t>(width_)) continue;
        tokens.erase(
            tokens.begin(),
            tokens.begin() + (tokens.size() - static_cast<size_t>(width_)));
        buffer.push_back(absl::StrJoin(tokens, string_separator_));
      }
    }
    output_row_splits[n_row_splits - 1] = buffer.size();

    // Set output values from the generated buffer.
    tflite::shim::TensorViewOr output_values_or;
    if (ctx->NumOutputs() == 1) {
      output_values_or = ctx->GetOutput(
          kValues, OutputValuesTensorShape(input_values_shape, width_));
    } else {
      if (buffer.size() >
          static_cast<size_t>(std::numeric_limits<int>::max())) {
        return absl::InvalidArgumentError(
            "output_values size exceeds int max.");
      }
      output_values_or =
          ctx->GetOutput(kValues, Shape({static_cast<int>(buffer.size())}));
    }
    if (!output_values_or.ok()) return output_values_or.status();
    auto& output_buffer =
        output_values_or.value()->template Data<tensorflow::tstring>();
    if (output_buffer.size() < buffer.size()) {
      return absl::InternalError(
          "output_values buffer smaller than generated output.");
    }
    size_t i = 0;
    for (const auto& v : buffer) output_buffer[i++] = v;
    return absl::OkStatus();
  }

 protected:
  inline static Shape OutputValuesTensorShape(const Shape& input_values_shape,
                                              const int64_t width) {
    // If the input shape is unknown, so is the output shape.
    if (input_values_shape.Rank() <= 0) return input_values_shape;

    Shape output_shape(input_values_shape);
    const int last_dim = output_shape->size() - 1;
    const int last_dim_size = input_values_shape->at(last_dim);
    if (last_dim_size == input_values_shape.kUnknownDim) return output_shape;
    (*output_shape)[last_dim] =
        (width <= 0 || last_dim_size < 0 || width > last_dim_size)
            ? 0
            : static_cast<int>(last_dim_size - width + 1);
    return output_shape;
  }

  // Both the input and output tensors use the same indices.
  static constexpr int kValues = 0;
  static constexpr int kRowSplitsStart = 1;

  int64_t width_ = 0;
  std::string string_separator_;
  absl::Status init_status_ =
      absl::FailedPreconditionError("Op not initialized.");
};

}  // namespace text
}  // namespace tensorflow

#endif  // TENSORFLOW_TEXT_CORE_KERNELS_NGRAMS_KERNEL_TEMPLATE_H_
