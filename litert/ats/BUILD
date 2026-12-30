# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# copybara:uncomment load(INTERNAL_PHYSICAL_MOBILE_TESTING_INFRA, "guitar", "guitar_workflow_test")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//litert/ats:ats.bzl", "litert_define_ats")

# copybara:uncomment load("//litert/ats:models.bzl", "CLASSICAL_ALL_MODELS")
load("//litert/build_common:litert_build_defs.bzl", "commandline_flag_copts", "if_oss", "litert_test")
load("//litert/integration_test:litert_device.bzl", "litert_device_test")
# copybara:uncomment load("//litert/integration_test/google:litert_device_guitar.bzl", "AI_EDGE_POSTSUBMIT_ATS_AOT_CNS_TMP_DIR", "litert_aot_models_cns_glob", "litert_exynos_mh_guitar_test", "litert_intel_openvino_mh_guitar_test", "litert_macos_mh_guitar_test", "litert_mediatek_mh_guitar_test", "litert_models_aot_compile_guitar_test", "litert_npu_aot_guitar_test", "litert_perfgate_upload_guitar_test", "litert_pixel_9_mh_guitar_test", "litert_pixel_mh_guitar_test", "litert_qualcomm_mh_guitar_test", "litert_windows_mh_guitar_test")

package(
    # copybara:uncomment default_applicable_licenses = ["@org_tensorflow//tensorflow:license"],
    default_visibility = [
        "//visibility:public",  # copybara:comment_replace "//litert:litert_public",
    ],
)

# SUITES ###########################################################################################

# Note: The `litert_define_ats` targets below define test suites that execute tests on-device
# using the underlying base `ats` binary compiled further down in this file.

XNNPACK_MODELS_DONT_REGISTER = [
    "depth_anything_v2",
    "hf_all_minilm_l6_v2",
    "hf_deberta_large_mnli",
    "hf_detr_resnet50_dc5",
    "hf_distil_whisper_small_no_cache",
    "hf_distil_whisper_small_with_cache_init",
    "hf_distilbert",
    "hf_dpt_large",
    "hf_emotion_english_distilroberta_base",
    "hf_mbart_large_50",
    "hf_mobilebert",
    "hf_mobilevit_small_e2e",
    "hf_pyannote_segmentation_3_0",
    "hf_segformer_512",
    "hf_splade_v2_distil",
    "hf_tinyclip_vit_8m_16_text_3m_yfcc15m",
    "hf_tinyroberta_squad2",
    "hf_tinyroberta_squad2_dynamic_batch",
    "hf_wav2vec2_base_960h",
    "hf_wav2vec2_base_960h_dynamic",
    "hf_yolos_tiny",
    "qai_hub_hf_wavlm_base_plus",
    "qai_hub_hf_whisper_base_decoder",
    "qai_hub_hf_whisper_base_encoder",
    "qai_hub_inception_v3",
    "qai_hub_openai_clip",
    "qai_hub_real_esrgan_x4plus",
    "qai_hub_resnet101",
    "qai_hub_xlsr",
    "snapml_StyleTransferNet",
    "timm_efficientformerv2_s0",
    "timm_pvt_v2_b1",
    "timm_pvt_v2_b3",
    "timm_resnest14d",
    "torchaudio_conformer",
    "torchaudio_deepspeech",
    "torchaudio_wav2vec2_base",
    "torchvision_convnext_tiny",
    "torchvision_deeplabv3_resnet101",
    "torchvision_deeplabv3_resnet50",
    "torchvision_densenet121",
    "torchvision_fcn_resnet50",
    "torchvision_inception_v3",
    "torchvision_resnet152",
    "torchvision_resnet18",
    "torchvision_resnet50",
    "torchvision_shufflenet_v2",
    "torchvision_swin_tiny",
    "torchvision_video_resnet2plus1d_18",
    "torchvision_video_resnet3d_18",
    "torchvision_video_resnetmc3_18",
    "torchvision_video_swin3d_tiny",
    "torchvision_wide_resnet101_2",
    "torchvision_wide_resnet50_2",
    "u2net_full",
    "u2net_lite",
    "whisper_tiny_decoder",
    "yolo11n",
    "yolox_tiny",
]

XNNPACK_DONT_REGISTER = [
    "(_i32<[^>]+>(?!_cst)|->[(][^)]*_i32)",  # XNNPACK does not support dynamic int32 math (allows int32 static constants)
    "Comparison",  # XNNPACK does not support Comparison ops
    "OneHot",  # XNNPACK does not support OneHot
    "Transformer",  # XNNPACK does not support TransformerLayer flex/custom ops
    "GroupNorm",  # XNNPACK does not support GroupNorm composite op
    "LayerNorm",  # XNNPACK does not support LayerNorm composite op
    "MoeExperts",  # XNNPACK does not support MoeExperts composite op
    "TflMoe",  # XNNPACK does not support TflMoe custom op
    "SdpaTransposed",  # XNNPACK does not support SdpaTransposed composite op
    "QkvNormRope",  # XNNPACK does not support QkvNormRope composite op
    "RmsNorm",  # XNNPACK does not support RmsNorm composite op
    "Rope",  # XNNPACK does not support Rope composite op
    "RuntimeBmm",  # XNNPACK does not support RuntimeBmm composite op
    "Swiglu",  # XNNPACK does not support SwiGLU op
    "SelectV2",  # XNNPACK does not support SelectV2
    "tfl\\.floor_div",  # XNNPACK does not support FloorDiv
    "tfl\\.pow",  # XNNPACK does not support Pow
    "tfl\\.prelu",  # XNNPACK requires PRelu alpha to be statically allocated
    "tfl\\.zeros_like",  # XNNPACK does not support ZerosLike
    "tfl\\.sign",  # XNNPACK does not support Sign
    "tfl\\.relu_0_to_1",  # XNNPACK does not support Relu0To1
    "tfl\\.elu",  # XNNPACK does not support Elu
    "tfl\\.reduce_prod",  # XNNPACK does not support ReduceProd
    "LogSoftmax",  # XNNPACK does not support LogSoftmax
    "Pooling",  # XNNPACK rejects pooling when stride > filter size
    "FullyConnected.*([23]d_i8,2d_i8|u8|SHUFFLED)",  # XNNPACK delegate at ToT does not yet support these FullyConnected presets
    "Sdpa.*f16",  # XNNPACK delegate does not support f16 SDPA
    "Sdpa.*x8x[0-9]+>.*x1x[0-9]+>",  # XNNPACK delegate does not support 8-head MQA decode
    "FullyConnected.*,2d_f32<[^>]+>(?!_cst)",
    "FullyConnected.*,1d_f32<[^>]+>(?!_cst)",
    "Transpose.*([(][78]d|[(][1-8]d_(i1|i4|i16|u16|i32|u32|i64|u64)<)",  # XNNPACK Transpose supports FP32, FP16, INT8, and UINT8 types up to rank 6
    "Dequantize.*(i4|f16)",  # XNNPACK delegate does not support INT4 or FP16 Dequantize
    "DequantizePerChannel",  # XNNPACK delegate does not support per-channel Dequantize
    "tfl\\.add_n",  # XNNPACK does not support AddN
    "tfl\\.broadcast_to",  # XNNPACK does not support BroadcastTo
    "tfl\\.cast.*_i1",  # XNNPACK Cast does not support bool (i1)
    "tfl\\.expand_dims",  # XNNPACK does not support ExpandDims
    # TODO(b/595243346): Re-enable once XNNPACK supports Gather and GatherNd.
    "tfl\\.gather([{]|_nd)",
    "tfl\\.leaky_relu.*_i16",  # XNNPACK LeakyRelu supports FP32 and INT8, not INT16
    "tfl\\.logical_",  # XNNPACK does not support LogicalAnd / LogicalOr / LogicalNot
    "tfl\\.mirror_pad",  # XNNPACK does not support MirrorPad
    # TODO(b/595281016): Re-enable once XNNPACK supports Pack.
    "tfl\\.pack[{]",
    "tfl\\.pad_v2",  # XNNPACK does not support Padv2
    "tfl\\.quantize.*_i16",  # XNNPACK Quantize does not support INT16
    "tfl\\.reduce_(all|any)",  # XNNPACK does not support ReduceAll / ReduceAny
    "tfl\\.reverse_v2",  # XNNPACK does not support ReverseV2
    "tfl\\.right_shift",  # XNNPACK does not support RightShift
    # TODO(b/595281016): Re-enable once XNNPACK supports INT16 Split and SplitV.
    "tfl\\.split[{].*_i16",
    "tfl\\.split_v",
    "tfl\\.squeeze",  # XNNPACK does not support Squeeze
    # TODO(b/595243346): Re-enable once XNNPACK StridedSlice supports non-unit strides, shrink_axis_mask != 0, and INT16.
    "StridedSliceNonUnit",
    "StridedSliceShrink",
    "StridedSliceUnitStride.*_i16",
    "tfl\\.tile",  # XNNPACK does not support Tile
    # TODO(b/595281016): Re-enable once XNNPACK supports Unpack.
    "tfl\\.unpack",
    "MaxPoolUnpool2d.*f16",  # XNNPACK MediaPipe MaxPoolingWithArgmax2D/MaxUnpooling2D supports FP32 only
]

YNNPACK_MODELS_DONT_REGISTER = [
    "depth_anything_v2",
    "hf_all_minilm_l6_v2",
    "hf_deberta_large_mnli",
    "hf_detr_resnet50_dc5",
    "hf_distil_whisper_small_no_cache",
    "hf_distil_whisper_small_with_cache_init",
    "hf_distilbert",
    "hf_dpt_large",
    "hf_emotion_english_distilroberta_base",
    "hf_mbart_large_50",
    "hf_mobilebert",
    "hf_mobilevit_small",
    "hf_pyannote_segmentation_3_0",
    "hf_segformer_512",
    "hf_splade_v2_distil",
    "hf_tinyclip_vit_8m_16_text_3m_yfcc15m",
    "hf_tinyroberta_squad2",
    "hf_tinyroberta_squad2_dynamic_batch",
    "hf_yolos_tiny",
    "isnet",
    "qai_hub_hf_wavlm_base_plus",
    "qai_hub_hf_whisper_base_decoder",
    "qai_hub_hf_whisper_base_encoder",
    "qai_hub_midas",
    "qai_hub_openai_clip",
    "qai_hub_real_esrgan_x4plus",
    "snapml_StyleTransferNet",
    "timm_efficientformerv2_s0",
    "torchaudio_conformer",
    "torchaudio_deepspeech",
    "torchaudio_wav2letter",
    "torchvision_deeplabv3_mobilenet_v3_large",
    "torchvision_deeplabv3_resnet101",
    "torchvision_deeplabv3_resnet50",
    "torchvision_fcn_resnet50",
    "torchvision_lraspp_mobilenet_v3_large",
    "torchvision_swin_tiny",
    "torchvision_video_resnet2plus1d_18",
    "torchvision_video_resnet3d_18",
    "torchvision_video_resnetmc3_18",
    "torchvision_video_swin3d_tiny",
    "u2net_full",
    "u2net_lite",
    "whisper_tiny_decoder",
    "whisper_tiny_encoder",
    "yamnet",
    "yolo11n",
    "yolox_tiny",
]

YNNPACK_DONT_REGISTER = [
    "Binary.*i32",  # YNNPACK does not support int32 binary arithmetic
    "Comparison",  # YNNPACK does not support Comparison ops
    "OneHot",  # YNNPACK does not support OneHot
    "SelectV2",  # YNNPACK does not support SelectV2
    "tfl\\.floor_div",  # YNNPACK does not support FloorDiv
    "tfl\\.zeros_like",  # YNNPACK does not support ZerosLike
    "tfl\\.reduce_prod",  # YNNPACK does not support ReduceProd
    "tfl\\.tile",  # YNNPACK does not support Tile (used in MQA TransformerLayer)
    "Rope.*_i32<[^>]+>_cst",  # YNNPACK Convert (Cast) does not support constant int32 position input in Rope decomposition subgraph
    "TflMoe",  # YNNPACK does not support ML Drift GPU custom "moe" op
    "FullyConnected.*(i4|u8)",  # YNNPACK delegate requires even output dims for INT4 weights and does not support UINT8 FullyConnected
    "Transpose.*[(][1-8]d_(i1|i16|u16|u32|i64|u64)<",  # YNNPACK Transpose supports FP32, FP16, INT4, INT8, UINT8, and INT32 types
    "DequantizePerChannel",  # YNNPACK delegate does not support per-channel Dequantize
    "tfl\\.add_n",  # YNNPACK does not support AddN
    "tfl\\.arg_(min|max)",  # YNNPACK does not support ArgMin / ArgMax
    "tfl\\.bitwise_xor",  # YNNPACK does not support BitwiseXor
    "tfl\\.broadcast_to",  # YNNPACK does not support BroadcastTo
    "tfl\\.cast.*(_i1|[(][^)]*_f32[^)]*[)]->[(][^)]*_i32|[(][^)]*_i32[^)]*[)]->[(][^)]*_i8)",  # YNNPACK Cast does not support bool, f32->i32, or i32->i8
    "tfl\\.expand_dims.*_i16",  # YNNPACK ExpandDims does not support INT16
    "tfl\\.floor_mod",  # YNNPACK does not support FloorMod
    "tfl\\.leaky_relu.*_i16",  # YNNPACK LeakyRelu does not support INT16
    "tfl\\.logical_",  # YNNPACK does not support LogicalAnd / LogicalOr / LogicalNot
    "tfl\\.mirror_pad",  # YNNPACK does not support MirrorPad
    # TODO(b/595281267): Re-enable once YNNPACK supports Pack.
    "tfl\\.pack[{]",
    "tfl\\.pad_v2.*_i16",  # YNNPACK Padv2 does not support INT16
    "tfl\\.prelu.*_i16",  # YNNPACK PRelu does not support INT16
    "tfl\\.quantize.*(_i16|[(][^)]*_i8[^)]*[)]->[(][^)]*_i8)",  # YNNPACK Quantize only supports f32->i8
    "tfl\\.reduce_(all|any)",  # YNNPACK does not support ReduceAll / ReduceAny
    "tfl\\.reverse_v2",  # YNNPACK does not support ReverseV2
    "tfl\\.right_shift",  # YNNPACK does not support RightShift
    # TODO(b/595281267): Re-enable once YNNPACK supports INT16 Split and SplitV.
    "tfl\\.split[{].*_i16",
    "tfl\\.split_v",
    "tfl\\.squeeze",  # YNNPACK does not support Squeeze
    # TODO(b/595243681): Re-enable once YNNPACK StridedSlice supports INT16 and shrink_axis_mask=1.
    "tfl\\.strided_slice.*(_i16|shrink_axis_mask=1)",
    # TODO(b/595281267): Re-enable once YNNPACK supports Unpack.
    "tfl\\.unpack",
    "MaxPoolUnpool2d",  # YNNPACK does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
]

BUILTIN_MODELS_DONT_REGISTER = [
    "hf_mbart_large_50",  # TODO(b/576864700): OOMs on 8 GB devices prior to executor lifetime fix.
]

YNNPACK_FALLBACK_MODELS_DONT_REGISTER = [
    "hf_mbart_large_50",  # TODO(b/576864700): OOMs on 8 GB devices prior to executor lifetime fix.
    "torchvision_video_resnet3d_18",  # TODO(b/576864700): Reference Conv3D fallback (~10m) causes target timeout.
    "torchvision_video_resnetmc3_18",  # TODO(b/576864700): Reference Conv3D fallback (~12m) causes target timeout.
]

# TODO(b/583889653): Re-enable once YNNPACK/Slinky pipeline compilation
# (slinky::deshadow / lift_constants prior to simplify) no longer overflows the
# 1 MB default Windows thread stack on large graphs.
YNNPACK_WINDOWS_MODELS_DONT_REGISTER = [
    "hf_hubert_large_ls960_ft",
    "hf_mms_300m",
    "timm_pvt_v2_b3",
    "torchvision_efficientnet_b5",
    "torchvision_efficientnet_b6",
    "torchvision_efficientnet_b7",
    "torchvision_maxvit_t",
]

# TODO(b/583889653): Additional partially-delegated models in
# YNNPACK_MODELS_DONT_REGISTER whose delegated YNNPACK subgraphs still overflow
# the 1 MB default Windows thread stack in fallback mode.
YNNPACK_FALLBACK_WINDOWS_MODELS_DONT_REGISTER = YNNPACK_WINDOWS_MODELS_DONT_REGISTER + [
    "depth_anything_v2",
    "hf_dpt_large",
    "hf_mobilebert",
    "hf_pyannote_segmentation_3_0",
    "qai_hub_hf_whisper_base_decoder",
    "qai_hub_hf_whisper_base_encoder",
    "qai_hub_real_esrgan_x4plus",
    "torchvision_video_resnet2plus1d_18",  # TODO(b/576864700): Reference Conv3D fallback (>50m) causes target timeout on Windows.
]

GPU_MODELS_DONT_REGISTER = [
    "depth_anything_v2",
    "hf_all_minilm_l6_v2",
    "hf_deberta_large_mnli",
    "hf_detr_resnet50_dc5",
    "hf_distil_whisper_small_no_cache",
    "hf_distil_whisper_small_with_cache_init",
    "hf_distilbert",
    "hf_dpt_large",
    "hf_emotion_english_distilroberta_base",
    "hf_mbart_large_50",
    "hf_mobilebert",
    "hf_splade_v2_distil",
    "hf_tinyclip_vit_8m_16_text_3m_yfcc15m",
    "hf_tinyroberta_squad2",
    "hf_tinyroberta_squad2_dynamic_batch",
    "hf_wav2vec2_base_960h",
    "hf_wav2vec2_base_960h_dynamic",
    "hf_yolos_tiny",
    "qai_hub_hf_wavlm_base_plus",
    "qai_hub_hf_whisper_base_decoder",
    "qai_hub_openai_clip",
    "qai_hub_real_esrgan_x4plus",
    "qai_hub_resnet101",
    "qai_hub_xlsr",
    "snapml_StyleTransferNet",
    "timm_resnest14d",
    "torchaudio_conformer",
    "torchaudio_wav2vec2_base",
    "torchvision_convnext_tiny",
    "torchvision_deeplabv3_resnet101",
    "torchvision_deeplabv3_resnet50",
    "torchvision_densenet121",
    "torchvision_fcn_resnet50",
    "torchvision_maxvit_t",
    "torchvision_resnet152",
    "torchvision_resnet18",
    "torchvision_resnet50",
    "torchvision_shufflenet_v2",
    "torchvision_swin_tiny",
    "torchvision_video_resnet2plus1d_18",
    "torchvision_video_resnet3d_18",
    "torchvision_video_resnetmc3_18",
    "torchvision_video_swin3d_tiny",
    "torchvision_wide_resnet101_2",
    "torchvision_wide_resnet50_2",
    "whisper_tiny_decoder",
    "yolox_tiny",
    # FP16 precision overflow (NaN) on OpenCL GPU:
    "hf_hubert_large_ls960_ft",
    "timm_efficientnet",
    "torchvision_efficientnet_b0",
    "torchvision_efficientnet_b1",
    "torchvision_efficientnet_b3",
    "torchvision_efficientnet_b4",
    "torchvision_efficientnet_b5",
    "torchvision_efficientnet_b6",
    "torchvision_efficientnet_b7",
]

BUILTIN_DONT_REGISTER = [
    "_f16",  # TFLite built-in kernels do not support FLOAT16 tensors
    "wf=SHUFFLED4x16INT8",  # Built-in FC needs a 2nd workspace output for this format
    "TflMoe",  # TFLite built-in CPU kernels do not support ML Drift GPU custom "moe" op
    "tfl\\.arg_min.*_i16",  # TFLite built-in ArgMin does not support INT16
    "MaxPoolUnpool2d",  # TFLite built-in CPU kernels do not register MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
]

BUILTIN_EXTRA_FLAGS = [
    "--cpu_kernel_mode=builtin",
    "--data_seed=42",
]

WEBGPU_BASE_DONT_REGISTER = [
    "Binary.*i32",
    "Comparison.*f32",  # WebGPU executes f32 graphs in FP16 precision, rounding close f32 inputs to equal under kExact
    "OneHot",
    "LogSoftmax",
    "Transpose.*[(]1d_",
    "Transpose.*[(][1-8]d_(f32|i1|i4|i8|u8|i16|u16|i32|u32|i64|u64)<",
    "FullyConnected",
    "BatchMatmul",
    "tfl[.]prelu",
    # TODO(b/593534502): Re-enable once ML Drift GPU supports quantized LeakyRelu (i8/i16).
    "tfl[.]leaky_relu.*_(i8|i16)<",
    # TODO(b/593574470): Re-enable once ML Drift GPU IR path supports ADD_N delegation.
    "tfl[.]add_n",
    # TODO(b/593574368): Re-enable once ML Drift GPU AddConstInput supports kTfLiteUInt32 (ABSL_CHECK crash).
    "tfl[.]right_shift",
    "tfl[.]arg_min",  # ML Drift GPU does not support ArgMin
    "tfl[.]arg_max.*f32",  # ML Drift GPU executes f32 ArgMax in FP16 precision, causing tie-break mismatches under kExact
    "tfl[.]quantize[{][^}]*[}]([(][1-8]d_(i8|i16)<|.*->[(][1-8]d_i16<)",  # ML Drift GPU Quantize does not support i8/i16 input or i16 output
    # TODO(b/593803245): Re-enable once ML Drift GPU FP32->INT8 Quantize meets bucket tolerance.
    "tfl[.]quantize.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i8<",
    "tfl[.]cast.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i32<",  # ML Drift GPU executes f32 Cast in FP16 precision, truncating before i32 conversion under kExact
    # TODO(b/593802692): Re-enable once ML Drift GPU on PowerVR (Pixel 10/11) fixes INT32->INT8 Cast mismatches.
    "tfl[.]cast.*[(][1-8]d_i32<[^>]*>[)]->[(][1-8]d_i8<",
    "tfl[.]zeros_like",
    "tfl[.]relu_0_to_1",
    "tfl[.]floor_div",
    "tfl[.]floor[{]",
    "tfl[.]ceil",
    "tfl[.]round",
    "tfl[.]expand_dims",  # ML Drift GPU does not support ExpandDims
    "tfl[.]squeeze",  # ML Drift GPU does not support Squeeze
    "tfl[.]broadcast_to",  # ML Drift GPU does not support BroadcastTo
    "tfl[.]tile.*_i16<",  # ML Drift GPU Tile does not support INT16
    "tfl[.]tile.*f32",  # ML Drift GPU executes f32 Tile in FP16 precision, failing kExact byte comparison
    "tfl[.]reverse_v2.*f32",  # ML Drift GPU executes f32 ReverseV2 in FP16 precision, failing kExact byte comparison
    # TODO(b/593793471): Re-enable once ML Drift GPU fixes 2D/3D quantized ReverseV2 (i8/i16) mismatches (see also b/590004220).
    "tfl[.]reverse_v2.*[(][23]d_(i8|i16)<",
    # TODO(b/595243667): Re-enable once ML Drift GPU supports 2D-index Gather, GatherNd, shrink_axis_mask=1 StridedSlice, and FP32 Gather/StridedSlice under kExact.
    "tfl[.]gather[{].*,2d_i32_cst",
    "tfl[.]gather[{].*f32",
    "tfl[.]gather_nd",
    "tfl[.]strided_slice.*shrink_axis_mask=1",
    "tfl[.]strided_slice.*f32",
    # TODO(b/595280761): Re-enable once ML Drift GPU supports INT16 Unpack, quantized Split/SplitV, and FP32 Pack/Unpack/Split/SplitV under kExact.
    "tfl[.]pack[{].*f32",
    "tfl[.]unpack[{].*f32",
    "tfl[.]unpack[{].*_i16<",
    "tfl[.]split[{]",
    "tfl[.]split_v",
    "tfl[.]pad_v2.*f32",  # ML Drift GPU executes f32 Padv2 in FP16 precision, failing kExact byte comparison
    # TODO(b/594077382): Re-enable once ML Drift GPU Padv2 uses constant_values instead of 0 for INT8.
    "tfl[.]pad_v2.*_i8<",
    # TODO(b/594076959): Re-enable once ML Drift GPU Padv2 supports or cleanly rejects INT16 constant_values without aborting.
    "tfl[.]pad_v2.*_i16<",
    "tfl[.]mirror_pad.*f32",  # ML Drift GPU executes f32 MirrorPad in FP16 precision, failing kExact byte comparison
    # TODO(b/568341769): Re-enable once ML Drift GPU delegates support SYMMETRIC MirrorPad.
    "tfl[.]mirror_pad[{]mode=SYMMETRIC[}]",
    "5d",
    "6d",
    "7d",
    "8d",
    "Swiglu.*3d_f(16|32)<(?!1x)",  # WebGPU accelerator does not support SwiGLU with batch > 1
    "QkvNormRope.*4d_f(16|32)<(?!1x)",  # WebGPU accelerator does not support QkvNormRope with batch > 1
    "SelectV2",
    "tfl[.]slice[{]",
    "RuntimeBmm.*(i4|i8)",  # WebGPU odml.runtime_bmm quantized external_weights expects RHS pre-swizzled by odml.cache_update
    "MoeExperts",  # ML Drift WebGPU delegate expects tfl.custom "moe" with 4D OHWI weights rather than shlo.composite "odml.moe_experts"
    "scaled_dot_product_attention",
    "Dequantize.*(i8|u8|i4)",  # ML Drift WebGPU does not support per-channel Dequantize, lacks INT4 Buffer2TensorConverter, and does not apply affine dequantization on quantized graph inputs
]

WEBGPU_MACOS_OVERRIDES = [
]

WEBGPU_WINDOWS_OVERRIDES = [
    "BinaryBroadcast.*tfl[.]pow",  # D3D12/DXC FP16 pow(x, y) rounding divergence on large broadcast outputs
]

litert_define_ats(
    name = "cpu_ats",
    backend = "cpu",
    dont_register = XNNPACK_DONT_REGISTER,
)

litert_define_ats(
    name = "ynnpack_cpu_ats",
    backend = "cpu",
    dont_register = YNNPACK_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
    ],
)

# Runs the TFLite built-in CPU kernels (no delegate) against the generator
# references. Used to guard refactoring of the built-in kernels.
litert_define_ats(
    name = "builtin_cpu_ats",
    backend = "cpu",
    dont_register = BUILTIN_DONT_REGISTER,
    extra_flags = BUILTIN_EXTRA_FLAGS,
)

litert_define_ats(
    name = "cpu_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = XNNPACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
)

litert_define_ats(
    name = "ynnpack_cpu_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = YNNPACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
)

litert_define_ats(
    name = "ynnpack_fallback_cpu_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = YNNPACK_FALLBACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--cpu_hint_fully_delegated=false",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
)

litert_define_ats(
    name = "builtin_cpu_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = BUILTIN_MODELS_DONT_REGISTER,
    extra_flags = [
        "--cpu_kernel_mode=builtin",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
)

litert_define_ats(
    name = "gpu_models_ats",
    backend = "gpu",
    do_register = ["ExtraModel"],
    dont_register = GPU_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
)

EXAMPLE_DO_REGISTER = [
    "tfl[.]sub.*f32",
    "tfl[.]mul.*f32",
]

litert_define_ats(
    name = "example_compile_ats",
    backend = "example",
    do_register = EXAMPLE_DO_REGISTER,
    mode = "compile_only",
)

litert_define_ats(
    name = "example_jit_ats",
    backend = "example",
    do_register = EXAMPLE_DO_REGISTER,
    mode = "jit",
)

litert_define_ats(
    name = "example_aot_ats",
    backend = "example",
    do_register = EXAMPLE_DO_REGISTER,
    mode = "aot",
)

QUALCOMM_DONT_REGISTER = [
    "CompositeOp",
    "Transformer",
    "hf_all_minilm_l6_v2",
    "whisper_tiny_decoder",
    "5d",  # Qualcomm QNN HTP only supports up to 4D/6D tensor layouts
    "6d",  # Qualcomm QNN HTP only supports up to 4D/6D tensor layouts
    "7d",  # Qualcomm QNN HTP only supports up to 4D/6D tensor layouts
    "8d",  # Qualcomm QNN HTP only supports up to 4D/6D tensor layouts
    "Binary.*i32",  # Qualcomm QNN does not support int32 binary arithmetic
    "OneHot",  # Qualcomm QNN compiler does not support dynamic depth/axis OneHot
    "tfl[.]zeros_like",  # Qualcomm QNN compiler does not support ZerosLike
    "tfl[.]reduce_prod",  # Qualcomm QNN reduce_prod exhibits numerical accumulation divergence
    "tfl[.]ceil.*f32",  # Qualcomm QNN ceil exhibits -0.0/-1.0 negative zero boundary mismatch on f32
    "Transpose.*[(]1d_",  # Qualcomm QNN Transpose requires multidimensional tensors (rank >= 2)
    "Transpose.*i4",  # Qualcomm QNN MemHandle registration does not support int4 graph I/O buffers
    "Transpose.*[(][1-8]d_(i32|u32|i64|u64)<",  # Qualcomm QNN Transpose does not support 32-bit and 64-bit integer I/O buffers
    "Transpose.*f32",  # Qualcomm QNN executes Transpose in FP16 precision
    "Pooling.*filter_height=14",  # Qualcomm QNN max pool filter size exceeds 11x11 hardware limit
    "Reduction.*sum.*->[(]0d",  # Qualcomm QNN does not support full reduction to 0D scalar
    "Pad.*4d_f32<4x1x5x5>",  # Boundary Pad permutation
    "FullyConnected.*u8",  # Qualcomm QNN does not support quantized UINT8 GEMM
    "FullyConnected.*,2d_f32[^c]",  # Qualcomm QNN does not support dynamic weights for FP32 FC
    "FullyConnected.*_cst.*,1d_f32[^c]",  # Qualcomm QNN does not support dynamic bias for FP32 FC
    "DequantizePerChannel",  # Qualcomm QNN does not support per-channel Dequantize
    "tfl[.]prelu.*_i16<",  # Qualcomm QNN does not support 16x8 mixed-dtype PRelu (int16 input with int8 alpha)
    "BitwiseXor",  # Qualcomm QNN does not support BitwiseXor
    "RightShift",  # Qualcomm QNN does not support RightShift
    "tfl[.]arg_min[{][^}]*[}][(][1-8]d_(i16|i32)<",  # Qualcomm QNN ArgMin does not support INT16 or INT32 inputs
    "tfl[.]cast.*_i8<",  # Qualcomm QNN Cast does not support INT8 conversions
    "tfl[.]floor_div.*[(][1-8]d_i32<",  # Qualcomm QNN does not support INT32 FloorDiv
    # TODO(b/595281153): Re-enable once Qualcomm QNN Pack supports INT16.
    "tfl[.]pack.*_i16<",
    "tfl[.]pad_v2.*_i16<",  # Qualcomm QNN Padv2 does not support INT16
    "tfl[.]squeeze.*_i16<",  # Qualcomm QNN Squeeze does not support INT16
    "tfl[.]tile.*_i16<",  # Qualcomm QNN Tile does not support INT16
    "MaxPoolUnpool2d",  # Qualcomm QNN does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
]

QUALCOMM_RUN_DONT_REGISTER = [
    "tfl[.]floor_div.*f32",  # Qualcomm QNN executes f32 floor_div in FP16 precision
    "Comparison.*f32",  # Qualcomm QNN executes f32 comparisons in FP16 precision, rounding close f32 inputs under kExact
    "SelectV2.*f32",  # Qualcomm QNN executes f32 SelectV2 in FP16 precision, failing kExact byte comparison
    "Slice.*f32",  # Qualcomm QNN executes f32 Slice in FP16 precision, failing kExact byte comparison
    "Dequantize.*i4",  # Qualcomm QNN MemHandle registration does not support int4 graph I/O buffers
    # TODO(b/593863122): Re-enable once Qualcomm QNN fixes 3D INT8 Gather with 2D constant indices (axis=2) mismatches.
    "tfl[.]gather[{]axis=2,batch_dims=0[}][(]3d_i8,2d_i32_cst[)]",
    # TODO(b/595243314): Re-enable once Qualcomm QNN FP32 Gather/GatherNd meets kExact under FP16 execution.
    "tfl[.]gather.*f32",
    # TODO(b/595281153): Re-enable once Qualcomm QNN FP32 Pack/Unpack/Split/SplitV meets kExact under FP16 execution.
    "tfl[.]pack.*f32",
    "tfl[.]unpack.*f32",
    "tfl[.]split(_v)?[{].*f32",
    "tfl[.]expand_dims.*f32",  # Qualcomm QNN executes f32 ExpandDims in FP16 precision, failing kExact byte comparison
    "tfl[.]squeeze.*f32",  # Qualcomm QNN executes f32 Squeeze in FP16 precision, failing kExact byte comparison
    "tfl[.]tile.*f32",  # Qualcomm QNN executes f32 Tile in FP16 precision, failing kExact byte comparison
    "tfl[.]reverse_v2.*f32",  # Qualcomm QNN executes f32 ReverseV2 in FP16 precision, failing kExact byte comparison
    "tfl[.]broadcast_to.*f32",  # Qualcomm QNN executes f32 BroadcastTo in FP16 precision, failing kExact byte comparison
    # TODO(b/595682339): Re-enable once Qualcomm QNN HTP zero-fills padded trailing columns on 2D FP32 Pad (24x12, 29x12).
    "tfl[.]pad[{][}][(]2d_f32<(24|29)x12>",
    "tfl[.]pad_v2.*f32",  # Qualcomm QNN executes f32 Padv2 in FP16 precision, failing kExact byte comparison
    "tfl[.]mirror_pad.*f32",  # Qualcomm QNN executes f32 MirrorPad in FP16 precision, failing kExact byte comparison
    # TODO(b/593862740): Re-enable once Qualcomm QNN Padv2 no longer corrupts padded bytes on quantized INT8 tensors.
    "tfl[.]pad_v2.*_i8<",
    # TODO(b/593863252): Re-enable once Qualcomm QNN Cast fixes INT32->BOOL and INT32->FP32 accuracy.
    "tfl[.]cast.*[(][1-8]d_i32<[^>]*>[)]->[(][1-8]d_(i1|f32)<",
    # TODO(b/594868609): Re-enable once Qualcomm QNN FP32 ArgMin/ArgMax avoids FP16 tie-break mismatches under kExact.
    "tfl[.]arg_(min|max).*f32",
]

QUALCOMM_SOC_MODELS = {
    "sm8450": "SM8450",
    "sm8550": "SM8550",
    "sm8650": "SM8650",
    "sm8750": "SM8750",
    "sm8850": "SM8850",
}

QUALCOMM_EXTRA_FLAGS = [
    "--data_seed=42",
    "--qualcomm_optimization_level=O3",
    "--qualcomm_htp_performance_mode=burst",
    "--qualcomm_log_level=info",
    "--qualcomm_use_fold_relu=true",
    "--qualcomm_use_conv_hmx=true",
]

litert_define_ats(
    name = "qualcomm_compile_ats",
    aot_shard_count = 32,
    backend = "qualcomm",
    dont_register = QUALCOMM_DONT_REGISTER,
    extra_flags = QUALCOMM_EXTRA_FLAGS,
    mode = "compile_only",
    soc_models = QUALCOMM_SOC_MODELS,
)

litert_define_ats(
    name = "qualcomm_jit_ats",
    backend = "qualcomm",
    dont_register = QUALCOMM_DONT_REGISTER + QUALCOMM_RUN_DONT_REGISTER,
    extra_flags = QUALCOMM_EXTRA_FLAGS,
    mode = "jit",
    soc_models = QUALCOMM_SOC_MODELS,
)

litert_define_ats(
    name = "qualcomm_aot_ats",
    aot_shard_count = 32,
    backend = "qualcomm",
    dont_register = QUALCOMM_DONT_REGISTER + QUALCOMM_RUN_DONT_REGISTER,
    extra_flags = QUALCOMM_EXTRA_FLAGS,
    mode = "aot",
    soc_models = QUALCOMM_SOC_MODELS,
)

QUALCOMM_MODELS_DONT_REGISTER = [
    # Unsupported ops / graph_prepare lowering failures in Qualcomm QNN HTP:
    "hf_all_minilm_l6_v2",
    "hf_detr_resnet50_dc5",
    "hf_mbart_large_50",
    "whisper_tiny_decoder",
    # Partially delegated models (contain ops not offloaded to QNN HTP under NPU-only execution):
    "hf_deberta_large_mnli",
    "hf_distilbert",
    "hf_emotion_english_distilroberta_base",
    "hf_mobilebert",
    "hf_tinyclip_vit_8m_16_text_3m_yfcc15m",
    "hf_tinyroberta_squad2",
    "hf_tinyroberta_squad2_dynamic_batch",
    "qai_hub_openai_clip",
    "qai_hub_xlsr",
    "snapml_StyleTransferNet",
    "torchvision_convnext_tiny",
    "torchvision_maxvit_t",
    "torchvision_swin_tiny",
    # Large models whose multi-SoC QNN HTP compilation exceeds the per-shard timeout:
    "depth_anything_v2",
    "hf_dpt_large",
    "hf_hubert_large_ls960_ft",
    "qai_hub_hf_wavlm_base_plus",
    "torchvision_deeplabv3_resnet101",
    "torchvision_video_resnet2plus1d_18",
    "torchvision_video_resnetmc3_18",
    "torchvision_video_swin3d_tiny",
]

litert_define_ats(
    name = "qualcomm_models_compile_ats",
    aot_shard_count = 24,
    # copybara:uncomment_begin(google-only)
    # aot_tags = [
    # "external",
    # "guitar",
    # "manual",
    # "notap",
    # ],
    # copybara:uncomment_end
    backend = "qualcomm",
    do_register = ["ExtraModel"],
    dont_register = QUALCOMM_MODELS_DONT_REGISTER,
    extra_flags = QUALCOMM_EXTRA_FLAGS,
    extra_models = ["@ats_models//:ats_models"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "compile_only",
    soc_models = QUALCOMM_SOC_MODELS,
)

litert_define_ats(
    name = "qualcomm_models_jit_ats",
    backend = "qualcomm",
    do_register = ["ExtraModel"],
    dont_register = QUALCOMM_MODELS_DONT_REGISTER,
    extra_flags = QUALCOMM_EXTRA_FLAGS + [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "jit",
    soc_models = QUALCOMM_SOC_MODELS,
)

litert_define_ats(
    name = "qualcomm_models_aot_ats",
    aot_shard_count = 24,
    backend = "qualcomm",
    do_register = ["ExtraModel"],
    dont_register = QUALCOMM_MODELS_DONT_REGISTER,
    extra_flags = QUALCOMM_EXTRA_FLAGS + [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["@ats_models//:ats_models"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "aot",
    soc_models = QUALCOMM_SOC_MODELS,
)

# copybara:uncomment_begin(google-only)
# GOOGLE_TENSOR_DONT_REGISTER = [
#     "CompositeOp",
#     "Transformer",
#     "hf_all_minilm_l6_v2",
#     "whisper_tiny_decoder",
#     "5d",
#     "6d",
#     "7d",
#     "8d",
#     "OneHot",  # Google Tensor compiler does not support OneHot
#     "tfl[.]prelu",  # Google Tensor compiler requires PRelu alpha to be statically allocated
#     "tfl[.]reduce_prod",  # Google Tensor compiler does not support ReduceProd
#     "tfl[.]mirror_pad",  # Google Tensor compiler does not support MirrorPad
#     # TODO(b/595243172): Re-enable once Google Tensor compiler accepts ATS StridedSlice configurations.
#     "tfl[.]strided_slice",
#     "Conv2d.*f16",  # Google Tensor compiler does not support FP16 Conv2d/DepthwiseConv2d
#     "FullyConnected.*(f16|i4|u8|SHUFFLED)",  # Google Tensor compiler does not support FP16, INT4, UINT8, or SHUFFLED FullyConnected
#     "FullyConnected.*,2d_f32<[^>]+>(?!_cst)",  # Google Tensor compiler does not support dynamic weights for FP32 FullyConnected
#     "FullyConnected.*,1d_f32<[^>]+>(?!_cst)",  # Google Tensor compiler does not support dynamic bias for FP32 FullyConnected
#     "LogSoftmax.*f16",  # Google Tensor compiler does not support FP16 LogSoftmax
#     "Pad.*f16",  # Google Tensor compiler does not support FP16 Pad
#     "average_pool_2d.*fa=RELU",  # Google Tensor compiler does not support fused RELU on AveragePool2d
#     "Transpose.*[(][1-8]d_(i1|i4|i64|u64)<",  # Google Tensor Transpose does not support i1, i4, i64, or u64 types
#     "Dequantize.*i4",  # Google Tensor compiler does not support INT4 Dequantize
#     "DequantizePerChannel",  # Google Tensor compiler does not support per-channel Dequantize
#     "MaxPoolUnpool2d",  # Google Tensor compiler does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
# ]
#
# GOOGLE_TENSOR_RUN_DONT_REGISTER = [
#     "BinaryNoBroadcast.*tfl[.]div.*i32",  # Google Tensor NPU rounds integer div towards -inf (floor_div) instead of truncating towards zero
#     "tfl[.]floor_div.*f32",  # Google Tensor NPU executes f32 floor_div in BF16 precision
#     "tfl[.]pow",  # Google Tensor NPU executes f32 pow in BF16 precision
#     "Comparison",  # Google Tensor NPU executes f32 comparisons in BF16 precision, rounding close inputs under kExact
#     "tfl[.]arg_(min|max).*f32",  # Google Tensor NPU executes f32 ArgMin/ArgMax in BF16 precision, causing tie-break mismatches under kExact
#     "tfl[.](exp|round|sin|cos)[{]",  # Google Tensor NPU executes f32 transcendental/rounding ops in BF16 precision
#     "tfl[.]sum.*[34]d_f32",  # Google Tensor NPU executes 3D/4D f32 sum reduction in BF16 precision
#     # TODO(b/593575993): Re-enable once Google Tensor G6 AOT 3/4-input FP32 AddN meets ATS tolerance (BF16 accumulation precision).
#     "tfl[.]add_n[{][}][(][1-4]d_f32,[1-4]d_f32,[1-4]d_f32",
#     "Transpose.*[234]d_f32",  # Google Tensor NPU executes 2D-4D f32 Transpose in BF16 precision, failing kExact byte comparison
#     "BatchMatmul.*f32",  # Google Tensor NPU executes f32 BatchMatmul in BF16 precision
#     "SelectV2.*f32",  # Google Tensor NPU executes f32 SelectV2 in BF16 precision, failing kExact byte comparison
#     "Slice.*f32",  # Google Tensor NPU executes f32 Slice in BF16 precision, failing kExact byte comparison
#     "tfl[.]expand_dims.*f32",  # Google Tensor NPU executes f32 ExpandDims in BF16 precision, failing kExact byte comparison
#     "tfl[.]squeeze.*f32",  # Google Tensor NPU executes f32 Squeeze in BF16 precision, failing kExact byte comparison
#     "tfl[.]tile.*f32",  # Google Tensor NPU executes f32 Tile in BF16 precision, failing kExact byte comparison
#     "tfl[.]reverse_v2.*f32",  # Google Tensor NPU executes f32 ReverseV2 in BF16 precision, failing kExact byte comparison
#     "tfl[.]broadcast_to.*f32",  # Google Tensor NPU executes f32 BroadcastTo in BF16 precision, failing kExact byte comparison
#     # TODO(b/595243172): Re-enable once Google Tensor NPU FP32 Gather/GatherNd meets kExact under BF16 execution.
#     "tfl[.]gather(_nd)?[{].*f32",
#     # TODO(b/595280000): Re-enable once Google Tensor NPU FP32 Pack/Unpack/Split/SplitV meets kExact under BF16 execution.
#     "tfl[.]pack[{].*f32",
#     "tfl[.]unpack[{].*f32",
#     "tfl[.]split(_v)?[{].*f32",
#     "tfl[.]pad_v2.*f32",  # Google Tensor NPU executes f32 Padv2 in BF16 precision, failing kExact byte comparison
#     "average_pool_2d.*padding=SAME",  # Google Tensor NPU SAME-padded AveragePool2d border divisor / BF16 rounding divergence
# ]
#
# GOOGLE_TENSOR_JIT_DONT_REGISTER = [
#     "tfl[.]reduce_(max|min).*4d_f32",  # Preinstalled on-device compiler executes 4D f32 reduce_max/min in BF16 precision under kExact
#     # TODO(b/593534252): Re-enable once preinstalled Pixel 11 compiler supports 4D bool ReduceAll/ReduceAny (keep_dims=false fails offload; keep_dims=true mismatches on multi-axis).
#     "tfl[.]reduce_(all|any).*4d_i1",
#     # TODO(b/593802516): Re-enable once preinstalled Pixel 11 compiler offloads quantized (i8/i16) ArgMin.
#     "tfl[.]arg_min.*_(i8|i16)<",
#     # TODO(b/593862701): Re-enable once preinstalled Pixel 11 compiler succeeds at runtime on Gather (axis=0) with 2D constant indices.
#     "tfl[.]gather[{]axis=0,batch_dims=0[}][(](1d_i32|3d_i8),2d_i32_cst[)]",
#     # TODO(b/595589778): Re-enable once preinstalled Pixel 11 compiler/firmware fixes 3D INT8 Gather (axis=1) with 1D constant indices (all-zero output / Tachyon VII firmware error code 10).
#     "tfl[.]gather[{]axis=1,batch_dims=0[}][(]3d_i8,1d_i32_cst[)]",
#     # TODO(b/595589176): Re-enable once preinstalled Pixel 11 compiler fixes 2D FP32 Pad with unit dim0 padded to >1.
#     "tfl[.]pad[{][}][(]2d_f32<1x[^>]+>.*->[(]2d_f32<(?!1x)",
#     # TODO(b/593862576): Re-enable once preinstalled Pixel 11 compiler fixes 2D-4D quantized (i8/i16) Padv2 mismatches.
#     "tfl[.]pad_v2.*[(][234]d_(i8|i16)<",
#     "tfl[.]mean.*4d_f(16|32)",  # Preinstalled on-device compiler 4D Mean reduction precision divergence
#     "BatchMatmul.*[23]d_f16,4d_f16",  # Preinstalled on-device compiler rank-asymmetric 4D FP16 BatchMatmul divergence
#     "FullyConnected.*[23]d_i8",  # Preinstalled on-device compiler does not offload 2D/3D INT8 FullyConnected
#     "LogSoftmax",  # Preinstalled on-device compiler does not offload LogSoftmax
# ]
#
# GOOGLE_TENSOR_SOC_MODELS = {
#     "g4": "Tensor_G4",
#     "g5": "Tensor_G5",
#     "g6": "Tensor_G6",
# }
#
# litert_define_ats(
#     name = "google_tensor_compile_ats",
#     aot_shard_count = 50,
#     backend = "google_tensor",
#     dont_register = GOOGLE_TENSOR_DONT_REGISTER,
#     mode = "compile_only",
#     soc_models = GOOGLE_TENSOR_SOC_MODELS,
# )
#
# litert_define_ats(
#     name = "google_tensor_jit_ats",
#     backend = "google_tensor",
#     dont_register = GOOGLE_TENSOR_DONT_REGISTER + GOOGLE_TENSOR_RUN_DONT_REGISTER + GOOGLE_TENSOR_JIT_DONT_REGISTER,
#     mode = "jit",
#     soc_models = GOOGLE_TENSOR_SOC_MODELS,
# )
#
# litert_define_ats(
#     name = "google_tensor_aot_ats",
#     aot_shard_count = 50,
#     backend = "google_tensor",
#     dont_register = GOOGLE_TENSOR_DONT_REGISTER + GOOGLE_TENSOR_RUN_DONT_REGISTER,
#     mode = "aot",
#     soc_models = GOOGLE_TENSOR_SOC_MODELS,
# )
#
# GOOGLE_TENSOR_MODELS_DONT_REGISTER = [
#     # Unsupported ops / dynamic shapes in Google Tensor compiler plugin:
#     "hf_all_minilm_l6_v2",
#     "whisper_tiny_decoder",
#     # Exceed Tensor_G4 SRAM working-set capacity or compiler lowering invariants:
#     "hf_dpt_large",
#     "hf_segformer_512",
#     "hf_tinyclip_vit_8m_16_text_3m_yfcc15m",
#     "isnet",
#     "qai_hub_hf_wavlm_base_plus",
#     "qai_hub_openai_clip",
#     "timm_regnety_120",
#     "torchvision_deeplabv3_resnet101",
#     "torchvision_deeplabv3_resnet50",
#     "torchvision_video_resnet2plus1d_18",
#     "torchvision_video_resnet3d_18",
#     "torchvision_video_resnetmc3_18",
#     "yolo11n",
#     # Large models whose multi-SoC AOT compilation exceeds the per-shard timeout:
#     "depth_anything_v2",
#     "hf_deberta_large_mnli",
#     "hf_detr_resnet50_dc5",
#     "hf_hubert_large_ls960_ft",
#     "hf_mbart_large_50",
#     "hf_mms_300m",
#     "hf_mobilebert",
#     "hf_pyannote_segmentation_3_0",
#     "hf_wav2vec2_base_960h_dynamic",
#     "qai_hub_hf_whisper_base_decoder",
#     "qai_hub_hf_whisper_base_encoder",
#     "qai_hub_real_esrgan_x4plus",
#     "timm_pvt_v2_b3",
#     "torchvision_efficientnet_b7",
#     "torchvision_maxvit_t",
#     "torchvision_swin_tiny",
#     "torchvision_video_swin3d_tiny",
#     "u2net_full",
#     "u2net_lite",
# ]
#
# GOOGLE_TENSOR_MODELS_JIT_DONT_REGISTER = [
#     # Partially delegated by the preinstalled on-device compiler on Pixel 11:
#     "hf_distil_whisper_small_no_cache",
#     "hf_distil_whisper_small_with_cache_init",
#     "qai_hub_midas",
#     "snapml_StyleTransferNet",
#     "timm_resnest14d",
#     "torchaudio_conformer",
#     "torchaudio_wav2letter",
#     "torchvision_deeplabv3_mobilenet_v3_large",
#     "torchvision_vgg16",
#     "whisper_tiny_encoder",
#     "yolox_tiny",
#     # BF16 precision divergence under the preinstalled on-device compiler on Pixel 11:
#     "timm_efficientnet",
#     "torchvision_densenet121",
#     "torchvision_efficientnet_b0",
#     "torchvision_efficientnet_b1",
#     "torchvision_efficientnet_b3",
#     "torchvision_efficientnet_b4",
#     "torchvision_efficientnet_b5",
#     "torchvision_efficientnet_b6",
# ]
#
# litert_define_ats(
#     name = "google_tensor_models_compile_ats",
#     aot_shard_count = 24,
#     aot_tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
#     backend = "google_tensor",
#     do_register = ["ExtraModel"],
#     dont_register = GOOGLE_TENSOR_MODELS_DONT_REGISTER,
#     extra_models = CLASSICAL_ALL_MODELS,
#     mode = "compile_only",
#     soc_models = GOOGLE_TENSOR_SOC_MODELS,
# )
#
# litert_define_ats(
#     name = "google_tensor_models_jit_ats",
#     backend = "google_tensor",
#     do_register = ["ExtraModel"],
#     dont_register = GOOGLE_TENSOR_MODELS_DONT_REGISTER + GOOGLE_TENSOR_MODELS_JIT_DONT_REGISTER,
#     extra_flags = [
#         "--iters_per_test=10",
#         "--max_ms_per_test=20000",
#     ],
#     extra_models = CLASSICAL_ALL_MODELS,
#     mode = "jit",
#     soc_models = GOOGLE_TENSOR_SOC_MODELS,
# )
#
# litert_define_ats(
#     name = "google_tensor_models_aot_ats",
#     backend = "google_tensor",
#     do_register = ["ExtraModel"],
#     dont_register = GOOGLE_TENSOR_MODELS_DONT_REGISTER,
#     extra_flags = [
#         "--iters_per_test=10",
#         "--max_ms_per_test=20000",
#     ],
#     extra_models = CLASSICAL_ALL_MODELS,
#     mode = "aot",
#     soc_models = GOOGLE_TENSOR_SOC_MODELS,
# )
#
# alias(
#     name = "google_tensor_ats",
#     actual = ":google_tensor_g5_jit_ats",
# )
#
# alias(
#     name = "google_tensor_ats_aot",
#     actual = ":google_tensor_g5_compile_ats",
# )
# copybara:uncomment_end

MEDIATEK_DONT_REGISTER = [
    "CompositeOp",
    "Transformer",
    "5d",
    "6d",
    "7d",
    "8d",
    "Binary.*i32",  # MediaTek NeuroPilot does not support int32 binary arithmetic
    "BinaryBroadcast.*[234]d_",  # MediaTek NeuroPilot rejects ATS bidirectional/rank-mismatched broadcasts
    "BatchMatmul.*[34]d",  # MediaTek NeuroPilot rejects ATS 1xB batch broadcasts on 3D/4D BatchMatmul
    "Comparison",  # MediaTek NeuroPilot does not support Comparison ops
    "OneHot",  # MediaTek NeuroPilot does not support OneHot
    "SelectV2",  # MediaTek NeuroPilot does not support SelectV2
    "LogSoftmax",  # MediaTek NeuroPilot does not support LogSoftmax
    "tfl[.]floor_div",  # MediaTek NeuroPilot does not support FloorDiv
    "tfl[.]floor_mod",  # MediaTek NeuroPilot does not support FloorMod
    "tfl[.]pow",  # MediaTek NeuroPilot does not support Pow
    "tfl[.]prelu",  # MediaTek NeuroPilot requires static PRelu alpha
    "tfl[.]add_n",  # MediaTek NeuroPilot does not support AddN
    "tfl[.]leaky_relu.*_(i8|i16)<",  # MediaTek NeuroPilot LeakyRelu only compiles FP32, not quantized i8/i16
    "tfl[.]cast",  # MediaTek NeuroPilot Cast rejects integer and bool ATS cast pairs
    # TODO(b/595243959): Re-enable once MediaTek NeuroPilot supports Gather, GatherNd, and ATS StridedSlice configurations.
    "tfl[.]gather(_nd)?[{]",
    "tfl[.]strided_slice",
    # TODO(b/595284397): Re-enable once MediaTek NeuroPilot supports Pack and SplitV.
    "tfl[.]pack",
    "tfl[.]split_v",
    "tfl[.]mirror_pad",  # MediaTek NeuroPilot does not support MirrorPad
    "tfl[.]expand_dims",  # MediaTek NeuroPilot does not support ExpandDims
    "tfl[.]squeeze",  # MediaTek NeuroPilot does not support Squeeze
    "tfl[.]reverse_v2",  # MediaTek NeuroPilot does not support ReverseV2
    "tfl[.]broadcast_to",  # MediaTek NeuroPilot does not support BroadcastTo
    "ArgMinMax",  # MediaTek NeuroPilot does not support ArgMax or ArgMin
    "LogicalNot",  # MediaTek NeuroPilot does not support LogicalNot
    "LogicalBinary",  # MediaTek NeuroPilot does not support LogicalAnd or LogicalOr
    "tfl[.]reduce_(all|any)",  # MediaTek NeuroPilot does not support ReduceAll or ReduceAny
    "BitwiseXor",  # MediaTek NeuroPilot does not support BitwiseXor
    "RightShift",  # MediaTek NeuroPilot does not support RightShift
    "tfl[.]reduce_min",  # MediaTek NeuroPilot does not support ReduceMin
    "tfl[.]reduce_prod",  # MediaTek NeuroPilot does not support ReduceProd
    "tfl[.](cos|sin|ceil|elu|exp|floor|log|neg|relu6|relu_0_to_1|relu_n1_to_1|round|sign|square|zeros_like)[{]",  # Unsupported Unary ops in MediaTek plugin
    "FullyConnected.*,1d_f32(?:<[^>]+>)?(?!_cst)",  # MediaTek NeuroPilot does not support dynamic bias for FP32 FullyConnected
    "FullyConnected.*f32(?:<[^>]+>)?,2d_i[48]",  # MediaTek NeuroPilot does not support hybrid FP32 activation with INT4/INT8 weights
    "FullyConnected.*2d_f16(?:<[^>]+>)?_cst[)]",  # MediaTek NeuroPilot requires bias tensor for FP16 FullyConnected
    "Slice.*4d_i32",  # MediaTek NeuroPilot does not support 4D INT32 Slice
    "Transpose.*[(][1-8]d_(i1|i4|i32|u32|i64|u64)",  # MediaTek NeuroPilot Transpose does not support i1, i4, 32-bit, or 64-bit integer tensors
    "Pooling.*(filter_width=(10|14)|filter_height=(12|14)|stride_h=3,filter_width=2)",  # MediaTek NeuroPilot pooling kernel size/stride hardware limits
    "average_pool_2d.*(filter_width=12|fa=RELU,padding=SAME,stride_w=3,stride_h=2)",  # MediaTek NeuroPilot AveragePool2d kernel size/fused activation limits
    "Dequantize.*i4",  # MediaTek NeuroPilot does not support INT4 Dequantize
    "MaxPoolUnpool2d",  # MediaTek NeuroPilot does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
    "whisper_tiny_decoder",
    "whisper_tiny_encoder",
    "hf_all_minilm_l6_v2",
    "qai_hub_real_esrgan_x4plus",
]

MEDIATEK_RUN_DONT_REGISTER = [
    "Transpose.*f32",  # MediaTek NeuroPilot relaxes FP32 to FP16 on device, failing kExact byte comparison
    "Slice.*f32",  # MediaTek NeuroPilot relaxes FP32 to FP16 on device, failing kExact byte comparison
    "tfl[.]tile.*f32",  # MediaTek NeuroPilot relaxes FP32 to FP16 on device, failing kExact byte comparison
    # TODO(b/595281943): Re-enable once MediaTek NeuroPilot FP32 Unpack/Split meets kExact under FP16 execution.
    "tfl[.]unpack[{].*f32",
    "tfl[.]split[{].*f32",
    "tfl[.]pad_v2.*f32",  # MediaTek NeuroPilot relaxes FP32 to FP16 on device, failing kExact byte comparison
    "Softmax.*[234]d_f16",  # MediaTek APU FP16 Softmax numerical precision divergence
    "DequantizePerChannel",  # MediaTek APU per-channel Dequantize produces numerical mismatches at runtime
]

MEDIATEK_SOC_MODELS = {
    "mt6877": "mt6877",
    "mt6985": "mt6985",
    "mt6989": "mt6989",
    "mt6991": "mt6991",
}

MEDIATEK_SOC_DONT_REGISTER = {
    "mt6877": [
        "BatchMatmul",  # MediaTek MDLA 3.0 (mt6877) does not support FP16/FP32 BatchMatmul
        "tfl[.]gelu",  # MediaTek MDLA 3.0 (mt6877) does not support Gelu
        "Transpose.*u16",  # MediaTek MDLA 3.0 (mt6877) does not support UINT16 Transpose
    ],
    "mt6985": [
        "FullyConnected.*i4",  # MediaTek APU 690 (mt6985) does not support INT4 weight unpacking
        "Transpose.*u16",  # MediaTek APU 690 (mt6985) does not support UINT16 Transpose
    ],
}

MEDIATEK_EXTRA_FLAGS = [
    "--data_seed=42",
    "--mediatek_performance_mode_type=turbo_boost",
    "--mediatek_optimization_hint=low_latency",
    "--mediatek_enable_l1_cache_optimizations=true",
]

litert_define_ats(
    name = "mediatek_compile_ats",
    aot_shard_count = 32,
    backend = "mediatek",
    dont_register = MEDIATEK_DONT_REGISTER,
    extra_flags = MEDIATEK_EXTRA_FLAGS,
    mode = "compile_only",
    soc_dont_register = MEDIATEK_SOC_DONT_REGISTER,
    soc_models = MEDIATEK_SOC_MODELS,
)

litert_define_ats(
    name = "mediatek_jit_ats",
    backend = "mediatek",
    dont_register = MEDIATEK_DONT_REGISTER + MEDIATEK_RUN_DONT_REGISTER,
    extra_flags = MEDIATEK_EXTRA_FLAGS,
    mode = "jit",
    soc_dont_register = MEDIATEK_SOC_DONT_REGISTER,
    soc_models = MEDIATEK_SOC_MODELS,
)

litert_define_ats(
    name = "mediatek_aot_ats",
    aot_shard_count = 32,
    backend = "mediatek",
    dont_register = MEDIATEK_DONT_REGISTER + MEDIATEK_RUN_DONT_REGISTER,
    extra_flags = MEDIATEK_EXTRA_FLAGS,
    mode = "aot",
    soc_dont_register = MEDIATEK_SOC_DONT_REGISTER,
    soc_models = MEDIATEK_SOC_MODELS,
)

MEDIATEK_MODELS_DONT_REGISTER = [
    # Unsupported ops, Int64 constant legalization crashes, or compilation timeouts in NeuroPilot:
    "depth_anything_v2",
    "hf_all_minilm_l6_v2",
    "hf_deberta_large_mnli",
    "hf_detr_resnet50_dc5",
    # TODO(b/595675629): Re-enable once MediaTek Neuron compilation succeeds on hf_distil_whisper_small_no_cache (mt6985/mt6989/mt6991).
    "hf_distil_whisper_small_no_cache",
    "hf_distilbert",
    "hf_dpt_large",
    "hf_emotion_english_distilroberta_base",
    "hf_hubert_large_ls960_ft",
    "hf_mbart_large_50",
    "hf_mms_300m",
    "hf_splade_v2_distil",
    "hf_tinyclip_vit_8m_16_text_3m_yfcc15m",
    "hf_tinyroberta_squad2_dynamic_batch",
    "hf_wav2vec2_base_960h",
    "hf_wav2vec2_base_960h_dynamic",
    "hf_yolos_tiny",
    "qai_hub_hf_wavlm_base_plus",
    "qai_hub_hf_whisper_base_decoder",
    "qai_hub_hf_whisper_base_encoder",
    "qai_hub_openai_clip",
    "qai_hub_xlsr",
    "snapml_StyleTransferNet",
    "timm_nfnet",
    "timm_regnety_120",
    "timm_resnest14d",
    "torchaudio_wav2vec2_base",
    "torchvision_deeplabv3_mobilenet_v3_large",
    "torchvision_deeplabv3_resnet101",
    "torchvision_deeplabv3_resnet50",
    "torchvision_densenet121",
    "torchvision_fcn_resnet50",
    "torchvision_maxvit_t",
    "torchvision_resnet18",
    "torchvision_swin_tiny",
    "torchvision_video_swin3d_tiny",
    "torchvision_wide_resnet50_2",
    "whisper_tiny_decoder",
    "yolox_tiny",
]

MEDIATEK_MODELS_RUN_DONT_REGISTER = [
    # Partially delegated models (contain ops not offloaded to MediaTek APU under NPU-only execution):
    "hf_distil_whisper_small_with_cache_init",
    "hf_mobilevit_small_e2e",
    "hf_pyannote_segmentation_3_0",
    "hf_tinyroberta_squad2",
    "qai_hub_real_esrgan_x4plus",
    "timm_efficientformer_l1",
    "timm_efficientformerv2_s0",
    "torchaudio_deepspeech",
    "torchaudio_wav2letter",
    "torchvision_convnext_tiny",
    # Models whose compiled DLA subgraphs fail on-device Neuron runtime preparation:
    "hf_mobilebert",
    "timm_pvt_v2_b1",
    "timm_pvt_v2_b3",
    "timm_vit_small_path16_224",
    "torchaudio_conformer",
    "torchvision_shufflenet_v2",
    "torchvision_video_resnet2plus1d_18",
    "torchvision_video_resnet3d_18",
    "torchvision_video_resnetmc3_18",
    "torchvision_vit_base_patch16",
]

litert_define_ats(
    name = "mediatek_models_compile_ats",
    aot_shard_count = 24,
    # copybara:uncomment_begin(google-only)
    # aot_tags = [
    # "external",
    # "guitar",
    # "manual",
    # "notap",
    # ],
    # copybara:uncomment_end
    backend = "mediatek",
    do_register = ["ExtraModel"],
    dont_register = MEDIATEK_MODELS_DONT_REGISTER,
    extra_flags = MEDIATEK_EXTRA_FLAGS,
    extra_models = ["@ats_models//:ats_models"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "compile_only",
    soc_models = MEDIATEK_SOC_MODELS,
)

litert_define_ats(
    name = "mediatek_models_jit_ats",
    backend = "mediatek",
    do_register = ["ExtraModel"],
    dont_register = MEDIATEK_MODELS_DONT_REGISTER + MEDIATEK_MODELS_RUN_DONT_REGISTER,
    extra_flags = MEDIATEK_EXTRA_FLAGS + [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "jit",
    soc_models = MEDIATEK_SOC_MODELS,
)

litert_define_ats(
    name = "mediatek_models_aot_ats",
    aot_shard_count = 24,
    backend = "mediatek",
    do_register = ["ExtraModel"],
    dont_register = MEDIATEK_MODELS_DONT_REGISTER + MEDIATEK_MODELS_RUN_DONT_REGISTER,
    extra_flags = MEDIATEK_EXTRA_FLAGS + [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["@ats_models//:ats_models"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "aot",
    soc_models = MEDIATEK_SOC_MODELS,
)

litert_define_ats(
    name = "gpu_ats",
    backend = "gpu",
    dont_register = [
        "Transformer",
        "scaled_dot_product_attention",
        "Binary.*i32",  # OpenCL delegate does not support int32 binary arithmetic
        "Comparison.*f32",  # OpenCL executes f32 graphs in FP16 precision, rounding close f32 inputs to equal under kExact
        "OneHot",  # OpenCL delegate does not support OneHot
        "LogSoftmax",  # OpenCL delegate does not support LogSoftmax
        "tfl[.]prelu",  # OpenCL delegate requires PRelu alpha to be statically allocated
        # TODO(b/593534502): Re-enable once ML Drift GPU supports quantized LeakyRelu (i8/i16).
        "tfl[.]leaky_relu.*_(i8|i16)<",
        # TODO(b/593574470): Re-enable once ML Drift GPU IR path supports ADD_N delegation.
        "tfl[.]add_n",
        # TODO(b/593574368): Re-enable once ML Drift GPU AddConstInput supports kTfLiteUInt32 (ABSL_CHECK crash).
        "tfl[.]right_shift",
        "tfl[.]arg_min",  # ML Drift GPU does not support ArgMin
        "tfl[.]arg_max.*f32",  # ML Drift GPU executes f32 ArgMax in FP16 precision, causing tie-break mismatches under kExact
        "tfl[.]quantize[{][^}]*[}]([(][1-8]d_(i8|i16)<|.*->[(][1-8]d_i16<)",  # ML Drift GPU Quantize does not support i8/i16 input or i16 output
        # TODO(b/593803245): Re-enable once ML Drift GPU FP32->INT8 Quantize meets bucket tolerance.
        "tfl[.]quantize.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i8<",
        "tfl[.]cast.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i32<",  # ML Drift GPU executes f32 Cast in FP16 precision, truncating before i32 conversion under kExact
        # TODO(b/593802692): Re-enable once ML Drift GPU on PowerVR (Pixel 10/11) fixes INT32->INT8 Cast mismatches.
        "tfl[.]cast.*[(][1-8]d_i32<[^>]*>[)]->[(][1-8]d_i8<",
        "tfl[.]zeros_like",  # OpenCL delegate does not support ZerosLike
        "tfl[.]relu_0_to_1",  # OpenCL delegate does not support Relu0To1
        "tfl[.]floor_div",  # OpenCL evaluates floor_div with FP16 precision boundary roundoffs
        "tfl[.]ceil.*f32",  # OpenCL ceil exhibits -0.0/-1.0 negative zero boundary mismatch on f32
        "tfl[.]expand_dims",  # ML Drift GPU does not support ExpandDims
        "tfl[.]squeeze",  # ML Drift GPU does not support Squeeze
        "tfl[.]broadcast_to",  # ML Drift GPU does not support BroadcastTo
        "tfl[.]tile.*_i16<",  # ML Drift GPU Tile does not support INT16
        "tfl[.]tile.*f32",  # ML Drift GPU executes f32 Tile in FP16 precision, failing kExact byte comparison
        "tfl[.]reverse_v2.*f32",  # ML Drift GPU executes f32 ReverseV2 in FP16 precision, failing kExact byte comparison
        # TODO(b/593793471): Re-enable once ML Drift GPU fixes 2D/3D quantized ReverseV2 (i8/i16) mismatches (see also b/590004220).
        "tfl[.]reverse_v2.*[(][23]d_i8<",
        # TODO(b/593837003): Re-enable 1D/4D i16 (and cover 2D/3D i16 under b/593793471) once ML Drift OpenCL no longer hangs on INT16 ReverseV2 on Qualcomm S22/S24 (Adreno 730/750).
        "tfl[.]reverse_v2.*_i16<",
        # TODO(b/595243667): Re-enable once ML Drift GPU supports 2D-index Gather, GatherNd, shrink_axis_mask=1 StridedSlice, and FP32 Gather/StridedSlice under kExact.
        "tfl[.]gather[{].*,2d_i32_cst",
        "tfl[.]gather[{].*f32",
        "tfl[.]gather_nd",
        "tfl[.]strided_slice.*shrink_axis_mask=1",
        "tfl[.]strided_slice.*f32",
        # TODO(b/595255999): Re-enable once ML Drift OpenCL no longer hangs on INT16 StridedSlice on Qualcomm S24 (Adreno 750) (see also b/593837003, b/593863207).
        "tfl[.]strided_slice.*_i16",
        # TODO(b/595280761): Re-enable once ML Drift GPU supports INT16 Unpack, quantized Split/SplitV, and FP32 Pack/Unpack/Split/SplitV under kExact.
        "tfl[.]pack[{].*f32",
        # TODO(b/593863207): Re-enable once ML Drift OpenCL no longer hangs on INT16 Pack on Qualcomm S22/S24 (Adreno 730/750).
        "tfl[.]pack[{].*_i16<",
        # TODO(b/595280761): Re-enable once ML Drift GPU supports INT16 Unpack, quantized Split/SplitV, and FP32 Unpack/Split/SplitV under kExact.
        "tfl[.]unpack[{].*f32",
        "tfl[.]unpack[{].*_i16<",
        "tfl[.]split[{]",
        "tfl[.]split_v",
        "tfl[.]pad_v2.*f32",  # ML Drift GPU executes f32 Padv2 in FP16 precision, failing kExact byte comparison
        # TODO(b/594077382): Re-enable once ML Drift GPU Padv2 uses constant_values instead of 0 for INT8.
        "tfl[.]pad_v2.*_i8<",
        # TODO(b/594076959): Re-enable once ML Drift GPU Padv2 supports or cleanly rejects INT16 constant_values without aborting.
        "tfl[.]pad_v2.*_i16<",
        "tfl[.]mirror_pad.*f32",  # ML Drift GPU executes f32 MirrorPad in FP16 precision, failing kExact byte comparison
        # TODO(b/568341769): Re-enable once ML Drift GPU delegates support SYMMETRIC MirrorPad.
        "tfl[.]mirror_pad[{]mode=SYMMETRIC[}]",
        "5d",  # OpenCL delegate only supports up to 4D tensor layouts
        "6d",  # OpenCL delegate only supports up to 4D tensor layouts
        "7d",  # OpenCL delegate only supports up to 4D tensor layouts
        "8d",  # OpenCL delegate only supports up to 4D tensor layouts
        "Transpose[^d].*[(]1d_",  # OpenCL Transpose requires multidimensional tensors (rank >= 2)
        "Transpose[^d].*[(][1-8]d_(f32|i1|i4|i8|u8|i16|u16|i32|u32|i64|u64)<",  # OpenCL Transpose executes in FP16 texture buffers; only explicit FP16 Transpose is supported
        "FullyConnected.*(i4|i8|u8)",  # OpenCL delegate does not support quantized INT4/INT8/UINT8 GEMM
        "FullyConnected.*_cst.*,1d_f32[^c]",  # OpenCL does not support dynamic bias
        "FullyConnected.*,2d_f32[^c]",  # OpenCL does not support dynamic weights
        "FullyConnected.*,2d_f32.*,1d_f32",  # OpenCL dynamic bias permutations
        "BatchMatmul.*2d.*,[34]d",  # OpenCL does not support rank-asymmetric batch broadcasting
        "BatchMatmul(?!.*_cst).*[34]d",  # OpenCL only supports 3D/4D BatchMatmul with constant 2D RHS (dynamic 3D/4D uses 1xB or rank-asymmetric broadcast)
        "Swiglu.*3d_f(16|32)<(?!1x)",  # GPU accelerator does not support SwiGLU with batch > 1
        "QkvNormRope.*4d_f(16|32)<(?!1x)",  # GPU accelerator does not support QkvNormRope with batch > 1
        "SelectV2",  # OpenCL SelectV2 rejects multidimensional if/else broadcasting and uses kExact on FP16-rounded f32
        "tfl[.]slice[{]",  # OpenCL Slice uses kExact byte comparison on FP16-rounded f32 buffers
        "RuntimeBmm.*(i4|i8)",  # GPU odml.runtime_bmm quantized external_weights expects RHS pre-swizzled by odml.cache_update
        "MoeExperts",  # ML Drift GPU delegate expects tfl.custom "moe" with 4D OHWI weights rather than shlo.composite "odml.moe_experts"
        "Dequantize.*(i8|u8|i4)",  # ML Drift OpenCL does not support per-channel Dequantize, lacks INT4 Buffer2TensorConverter, and does not apply affine dequantization on quantized graph inputs
        # TODO(b/576190160): Investigate GroupNorm numerical mismatch and SIGKILL on Qualcomm S26 (Adreno 840).
        "GroupNorm",
        "hf_all_minilm_l6_v2",
        "whisper_tiny_decoder",
        "torchvision_resnet18",
        "whisper_tiny_encoder",
        "qai_hub_real_esrgan_x4plus",
    ],
    extra_flags = [
        "--data_seed=42",
    ],
)

INTEL_OPENVINO_DONT_REGISTER = [
    "CompositeOp",
    "Transformer",
    "TflMoe",  # OpenVINO plugin does not support TflMoe custom op
    "MaxPoolUnpool2d",  # OpenVINO plugin does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
    "5d",
    "6d",
    "7d",
    "8d",
    "BinaryBroadcast.*[234]d_",  # Intel NPU VCL compiler rejects ATS bidirectional batch broadcasts on 2D-4D tensors
    "LogSoftmax",  # OpenVINO plugin does not support LogSoftmax
    "tfl[.]reduce_min",  # OpenVINO plugin does not support ReduceMin
    "tfl[.]reduce_prod",  # OpenVINO plugin does not support ReduceProd
    "tfl[.](ceil|elu|floor|neg|relu6|relu_n1_to_1|round|zeros_like)[{]",  # Unsupported Unary ops in OpenVINO plugin
    "FullyConnected.*SHUFFLED",  # OpenVINO TFLite frontend does not support SHUFFLED4x16INT8 weights
    "Transpose.*[(][1-8]d_(i1|i4|i8|u8|i16|u16|i32|u32|i64|u64)",  # OpenVINO NPU VCL compiler rejects integral Transpose with per-channel affine quantization
    "DequantizePerChannel.*i4",  # OpenVINO NPU5010 (PTL) VCL compiler fails ConvertVPUASM2NPUReg50XX (Unsupported DMA data conversion) on non-innermost per-channel INT4 Dequantize
    "average_pool_2d.*filter_width=10",  # Intel NPU pooling kernel width hardware limit
    "tfl[.]add_n",  # OpenVINO plugin does not support AddN
    "tfl[.]arg_min",  # OpenVINO plugin does not support ArgMin
    "tfl[.]bitwise_xor",  # OpenVINO plugin does not support BitwiseXor
    # TODO(b/593863018): Re-enable once OpenVINO NPU vpux-compiler handles INT8 <-> BOOL ConvertOp (si8 <-> i8) in OneShotBufferizeVPU2VPUIP.
    "tfl[.]cast[{][^}]*[}][(][1-8]d_(i8[)]->[(][1-8]d_i1|i1[)]->[(][1-8]d_i8)[)]",
    # TODO(b/593779784): Re-enable once OpenVINO NPU vpux-compiler no longer segfaults on 2D-4D quantized ReverseV2 (i8/i16).
    "tfl[.]reverse_v2.*[(][234]d_(i8|i16)<",
    # TODO(b/593779384): Re-enable once OpenVINO NPU4000 (LNL) vpux-compiler handles SplitOverBatch on 4D FP32 ReverseV2.
    "tfl[.]reverse_v2.*[(]4d_f32<",
    # TODO(b/593862995): Re-enable once OpenVINO NPU vpux-compiler compiles 3D INT32 Gather (axis=1) without 0x78000004.
    "tfl[.]gather[{]axis=1,batch_dims=0[}][(]3d_i32,1d_i32_cst[)]",
    # TODO(b/595280998): Re-enable once Intel OpenVINO plugin supports SplitV.
    "tfl[.]split_v",
    # TODO(b/593862994): Re-enable once OpenVINO NPU vpux-compiler compiles 4D INT16 Unpack (axis=0) without 0x78000004.
    "tfl[.]unpack[{]num=2,axis=0[}][(]4d_i16[)]",
    # TODO(b/593863123): Re-enable once OpenVINO compiler plugin reads MIRROR_PAD mode instead of hardcoding REFLECT.
    "tfl[.]mirror_pad[{]mode=SYMMETRIC[}]",
    # TODO(b/593863630): Re-enable once OpenVINO NPU4000 (LNL) vpux-compiler compiles 2D FP32 Padv2 without 0x78000004.
    "tfl[.]pad_v2.*[(]2d_f32<",
    "tfl[.]right_shift",  # OpenVINO plugin does not support RightShift
    "tfl[.]squeeze",  # OpenVINO plugin does not support Squeeze
    "hf_all_minilm_l6_v2",
    "whisper_tiny_decoder",
    "qai_hub_real_esrgan_x4plus",
]

INTEL_OPENVINO_RUN_DONT_REGISTER = [
    "Comparison",  # Intel NPU executes f32 comparisons in FP16 precision under kExact and fails runtime/accuracy on greater/greater_equal
    "OneHot",  # Intel NPU runtime fails to execute OneHot on PTL hardware
    "SelectV2.*f32",  # Intel NPU executes f32 SelectV2 in FP16 precision, failing kExact byte comparison
    "Slice.*f32",  # Intel NPU executes f32 Slice in FP16 precision, failing kExact byte comparison
    "Transpose.*f32",  # Intel NPU executes f32 Transpose in FP16 precision, failing kExact byte comparison
    "tfl[.]expand_dims.*f32",  # Intel NPU executes f32 ExpandDims in FP16 precision, failing kExact byte comparison
    "tfl[.]tile.*f32",  # Intel NPU executes f32 Tile in FP16 precision, failing kExact byte comparison
    "tfl[.]reverse_v2.*f32",  # Intel NPU executes f32 ReverseV2 in FP16 precision, failing kExact byte comparison
    "tfl[.]broadcast_to.*f32",  # Intel NPU executes f32 BroadcastTo in FP16 precision, failing kExact byte comparison
    # TODO(b/595243606): Re-enable once Intel OpenVINO NPU FP32 Gather/GatherNd meets kExact under FP16 execution.
    "tfl[.]gather(_nd)?[{].*f32",
    # TODO(b/595280998): Re-enable once Intel OpenVINO NPU FP32 Pack/Unpack/Split meets kExact under FP16 execution.
    "tfl[.](pack|unpack|split)[{].*f32",
    "tfl[.](pad_v2|mirror_pad).*f32",  # Intel NPU executes f32 Padv2/MirrorPad in FP16 precision, failing kExact byte comparison
    "FullyConnected.*(i4|i8)",  # Intel NPU quantized INT4/INT8 FullyConnected exhibits dequantization rounding divergence
    "Pooling.*padding=SAME",  # Intel NPU SAME-padded pooling exhibits boundary padding rounding divergence
    # TODO(b/593534503): Re-enable once Intel OpenVINO NPU JIT/runtime handles quantized LeakyRelu (i8/i16) and Prelu accurately.
    "tfl[.]leaky_relu.*_(i8|i16)<",
    "tfl[.]prelu",
    # TODO(b/593574766): Re-enable once Intel OpenVINO NPU computes floor modulo instead of truncating remainder for INT32 FLOOR_MOD.
    "tfl[.]floor_mod",
    "tfl[.]arg_max.*f32",  # Intel NPU executes f32 ArgMax in FP16 precision, risking tie-break mismatches under kExact
    "tfl[.]cast.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i32<",  # Intel NPU executes f32 Cast in FP16 precision, truncating before i32 conversion under kExact
    # TODO(b/595685530): Re-enable once Intel OpenVINO NPU JIT no longer crashes compiling 4D INT8 StridedSlice.
    "tfl[.]strided_slice.*[(]4d_i8,",
    # TODO(b/595685639): Re-enable once Intel OpenVINO NPU (Android PTL) invokes 1D INT16 ReverseV2 without wedging subsequent inferences.
    "tfl[.]reverse_v2.*[(]1d_i16,",
    # TODO(b/595684575): Re-enable once Intel OpenVINO NPU (Panther Lake) fixes quantized INT8/INT16 and INT32->BOOL Cast byte mismatches.
    "tfl[.]gather_nd[{].*_i8",
    "tfl[.]strided_slice.*_i16",
    "tfl[.]pack[{].*(_i16|[(]2d_i8,)",
    "tfl[.]unpack[{].*_i16",
    "tfl[.]split[{].*_i16",
    "tfl[.]expand_dims[{].*(_i16|[(][23]d_i8,)",
    "tfl[.]tile[{].*_(i8|i16)",
    "tfl[.]reverse_v2.*[(]1d_i8,",
    "tfl[.]broadcast_to[{].*->[(]4d_i8",
    "tfl[.]pad_v2[{].*_(i8|i16)",
    "tfl[.]mirror_pad[{]mode=REFLECT[}][(]4d_i8,",
    "tfl[.]quantize[{].*_i16",
    "tfl[.]cast[{][^}]*[}][(][1-8]d_i32[)]->[(][1-8]d_i1[)]",
]

INTEL_OPENVINO_SOC_MODELS = {
    "lnl": "LNL",
    "ptl": "PTL",
}

litert_define_ats(
    name = "intel_openvino_compile_ats",
    aot_shard_count = 32,
    backend = "intel_openvino",
    dont_register = INTEL_OPENVINO_DONT_REGISTER,
    mode = "compile_only",
    soc_models = INTEL_OPENVINO_SOC_MODELS,
)

litert_define_ats(
    name = "intel_openvino_jit_ats",
    backend = "intel_openvino",
    dont_register = INTEL_OPENVINO_DONT_REGISTER + INTEL_OPENVINO_RUN_DONT_REGISTER,
    mode = "jit",
    soc_models = INTEL_OPENVINO_SOC_MODELS,
)

litert_define_ats(
    name = "intel_openvino_aot_ats",
    aot_shard_count = 32,
    backend = "intel_openvino",
    dont_register = INTEL_OPENVINO_DONT_REGISTER + INTEL_OPENVINO_RUN_DONT_REGISTER,
    mode = "aot",
    soc_models = INTEL_OPENVINO_SOC_MODELS,
)

INTEL_OPENVINO_MODELS_DONT_REGISTER = [
    # OpenVINO NPU vpux-compiler aborts (LLVM ERROR: Failed to infer result
    # type(s) on IE.Add, non-broadcastable dimensions pair '549' and '12'):
    "qai_hub_hf_wavlm_base_plus",
]

litert_define_ats(
    name = "intel_openvino_models_compile_ats",
    aot_shard_count = 24,
    # copybara:uncomment_begin(google-only)
    # aot_tags = [
    # "external",
    # "guitar",
    # "manual",
    # "notap",
    # ],
    # copybara:uncomment_end
    backend = "intel_openvino",
    do_register = ["ExtraModel"],
    dont_register = INTEL_OPENVINO_MODELS_DONT_REGISTER,
    extra_models = ["@ats_models//:ats_models"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "compile_only",
    soc_models = INTEL_OPENVINO_SOC_MODELS,
)

INTEL_OPENVINO_WINDOWS_OVERRIDES = [
    "BatchMatmul.*([34]d_f(16|32),4d_f(16|32)|4d_f(16|32),3d_f(16|32))",  # Windows Intel NPU driver (compiler 7.29) fails to offload 3D/4D broadcast BatchMatmul shapes
]

INTEL_OPENVINO_WINDOWS_MODELS_RUN_DONT_REGISTER = [
    # Intel NPU runtime device hang/reset during invoke (ZE_RESULT_ERROR_DEVICE_LOST):
    "hf_pyannote_segmentation_3_0",
    "torchaudio_deepspeech",  # Intel NPU driver 1004778 (compiler 8.1)
]

INTEL_OPENVINO_WINDOWS_MODELS_DONT_REGISTER = [
    # Shared unsupported OpenVINO models:
    "hf_all_minilm_l6_v2",
    "qai_hub_real_esrgan_x4plus",
    "whisper_tiny_decoder",
    # OpenVINO NPU VCL shape inference compilation failures (ZE_RESULT_ERROR_INVALID_NULL_POINTER):
    "hf_segformer_512",
    "timm_pvt_v2_b1",
    "timm_pvt_v2_b3",
    # OpenVINO NPU vpux-compiler ReshapeMatMulInputs incompatible batch dimension failures:
    "hf_tinyroberta_squad2_dynamic_batch",
    "torchaudio_conformer",
    # OpenVINO NPU vpux-compiler aborts (LLVM ERROR on sdpa_extended_pattern IE.Add):
    "qai_hub_hf_wavlm_base_plus",
    "torchvision_swin_tiny",
    "torchvision_video_swin3d_tiny",
] + INTEL_OPENVINO_WINDOWS_MODELS_RUN_DONT_REGISTER

litert_define_ats(
    name = "intel_openvino_windows_jit_ats",
    backend = "intel_openvino",
    dont_register = INTEL_OPENVINO_DONT_REGISTER + INTEL_OPENVINO_RUN_DONT_REGISTER + INTEL_OPENVINO_WINDOWS_OVERRIDES,
    mode = "jit",
    platform = "windows",
    soc_models = {"ptl": "PTL"},
)

litert_define_ats(
    name = "intel_openvino_windows_models_jit_ats",
    backend = "intel_openvino",
    do_register = ["ExtraModel"],
    dont_register = INTEL_OPENVINO_WINDOWS_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "jit",
    platform = "windows",
    soc_models = {"ptl": "PTL"},
    # 83 full models take ~51m in-binary (~40m NPU JIT compile + ~9m single-threaded
    # CPU reference on 3D video ResNets); allow 90m execution (120m job timeout
    # including allocation wait). Manual test runs also need
    # --test_timeout=7500 (Guitar sets per_target_time_limit_secs).
    # TODO(b/481055324): Multi-thread ATS CpuReference (and evaluate persistent
    # Windows compiler caching / Host-AOT) to reduce full-model runtime.
    test_timeout_sec = 5400,
)

litert_define_ats(
    name = "intel_openvino_windows_aot_ats",
    aot_shard_count = 32,
    backend = "intel_openvino",
    dont_register = INTEL_OPENVINO_DONT_REGISTER + INTEL_OPENVINO_RUN_DONT_REGISTER,
    mode = "aot",
    platform = "windows",
    soc_models = {"ptl": "PTL"},
)

litert_define_ats(
    name = "intel_openvino_windows_models_aot_ats",
    aot_shard_count = 24,
    backend = "intel_openvino",
    do_register = ["ExtraModel"],
    dont_register = INTEL_OPENVINO_MODELS_DONT_REGISTER + INTEL_OPENVINO_WINDOWS_MODELS_RUN_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["@ats_models//:ats_models"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "aot",
    platform = "windows",
    soc_models = {"ptl": "PTL"},
)

# copybara:uncomment_begin(google-only)
# APPLE_COREAI_DONT_REGISTER = [
#     "AddN",  # LiteRT shape inferer does not support ADD_N
#     "BitwiseXor",  # LiteRT shape inferer does not support BITWISE_XOR
#     "Dequantize.*i4",  # CoreAI dispatch runtime cannot bind INT4 runtime ports
#     "FullyConnected.*SHUFFLED",  # Apple CoreAI compiler only supports DEFAULT weights_format (not SHUFFLED4x16INT8)
#     "LogSoftmax",  # Apple CoreAI compiler does not support LOG_SOFTMAX
#     "MaxPoolUnpool2d",  # Apple CoreAI compiler does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
#     "MoeExperts",  # Apple CoreAI compiler does not support GATHER inside odml.moe_experts
#     "RightShift",  # LiteRT shape inferer does not support RIGHT_SHIFT
#     "RuntimeBmm.*i4",  # CoreAI dispatch runtime cannot bind INT4 runtime ports
#     "TflMoe",  # Apple CoreAI compiler does not support custom TflMoe op
#     "Transpose.*[(][1-8]d_i4",  # CoreAI dispatch runtime cannot bind INT4 runtime ports
#     "tfl[.]arg_min",  # Apple CoreAI compiler does not support ARG_MIN
#     "tfl[.](ceil|elu|floor|neg|relu6|relu_n1_to_1|round|square|zeros_like)[{]",  # Unsupported unary ops in Apple CoreAI compiler
#     "tfl[.]expand_dims",  # Apple CoreAI compiler does not support EXPAND_DIMS
#     # TODO(b/595242710): Re-enable once Apple CoreAI compiler supports GATHER and STRIDED_SLICE.
#     "tfl[.]gather[{]",
#     "tfl[.]mirror_pad",  # Apple CoreAI compiler does not support MIRROR_PAD
#     "tfl[.]pad_v2.*[(][1-8]d_(i8|i16)",  # Apple CoreAI compiler dequantizes quantized Padv2 constant_values into a non-constant tensor
#     "tfl[.]prelu",  # Apple CoreAI compiler does not support PRELU
#     # TODO(b/595281268): Re-enable once Apple CoreAI compiler supports SPLIT and SPLIT_V.
#     "tfl[.]split[{]",
#     "tfl[.]split_v",
#     "tfl[.]squeeze",  # Apple CoreAI compiler does not support SQUEEZE
#     # TODO(b/595242710): Re-enable once Apple CoreAI compiler supports STRIDED_SLICE.
#     "tfl[.]strided_slice",
# ]
#
# APPLE_COREAI_RUN_DONT_REGISTER = [
#     "BatchMatmul.*(2d_f16,3d_f16|3d_f16,2d_f16_cst)",  # Apple CoreAI ANE FP16 BatchMatmul numerical divergence
#     "FullyConnected.*i4_cst",  # SIGSEGV (exit 139) during macOS 27+ ANE inference with INT4 weights
#     "Swiglu.*3d_f16",  # Apple CoreAI ANE FP16 SwiGLU numerical divergence
#     "Transpose.*[(][2345]d_i16",  # Apple CoreAI ANE 2D-5D INT16 Transpose kExact mismatch
#     # TODO(b/596091331): Re-enable once Apple CoreAI ANE handles INT32 GatherNd accurately.
#     "tfl[.]gather_nd[{][}][(][1-8]d_i32",
# ]
#
# APPLE_COREAI_SOC_MODELS = {
#     "apple_silicon": "APPLE_SILICON",
# }
#
# litert_define_ats(
#     name = "apple_coreai_compile_ats",
#     aot_shard_count = 32,
#     backend = "apple_coreai",
#     dont_register = APPLE_COREAI_DONT_REGISTER,
#     mode = "compile_only",
#     platform = "macos",
#     soc_models = APPLE_COREAI_SOC_MODELS,
# )
#
# litert_define_ats(
#     name = "apple_coreai_aot_ats",
#     aot_shard_count = 32,
#     backend = "apple_coreai",
#     dont_register = APPLE_COREAI_DONT_REGISTER + APPLE_COREAI_RUN_DONT_REGISTER,
#     extra_flags = [
#         "--apple_coreai_compute_unit=neural_engine",
#     ],
#     mode = "aot",
#     platform = "macos",
#     soc_models = APPLE_COREAI_SOC_MODELS,
# )
#
# copybara:uncomment_end
SAMSUNG_DONT_REGISTER = [
    "whisper_tiny_decoder",
    "hf_all_minilm_l6_v2",
    "hf_mobilevit_small",
    "5d",
    "6d",
    "tfl.elu",
    "tfl.neg",
    "tfl.square",
    "tfl.zeros_like",
    "tfl.round",
    "tfl.sign",
    "tfl[.]arg_min",  # Samsung compiler does not support ArgMin
    "tfl[.]add_n",  # Samsung compiler does not support AddN
    "tfl[.]floor_mod",  # Samsung compiler does not support FloorMod
    "tfl[.]logical_not",  # Samsung compiler does not support LogicalNot
    "tfl[.]logical_or",  # Samsung compiler does not support LogicalOr
    "tfl[.]bitwise_xor",  # Samsung compiler does not support BitwiseXor
    "tfl[.]right_shift",  # Samsung compiler does not support RightShift
    "tfl[.]floor_div[{][}][(][34]d_i32<",  # Exynos AI LiteCore lacks Permute legalization for 3D/4D INT32 FloorDiv
    "tfl[.]expand_dims",  # Samsung Exynos plugin does not support ExpandDims
    "tfl[.]squeeze",  # Samsung Exynos plugin does not support Squeeze
    "tfl[.]tile",  # Samsung Exynos plugin does not support Tile
    # TODO(b/595280241): Re-enable once Samsung Exynos plugin supports Pack and SplitV.
    "tfl[.]pack[{]",
    "tfl[.]split_v",
    "MaxPoolUnpool2d",  # Samsung Exynos NPU does not support MediaPipe custom MaxPoolingWithArgmax2D/MaxUnpooling2D ops
]

SAMSUNG_SOC_MODELS = {
    "e9955": "E9955",
    "e9965": "E9965",
}

litert_define_ats(
    name = "samsung_compile_ats",
    aot_shard_count = 32,
    aot_tags = [
        "manual",
        "notap",
    ],
    backend = "samsung",
    dont_register = SAMSUNG_DONT_REGISTER,
    mode = "compile_only",
    soc_models = SAMSUNG_SOC_MODELS,
)

litert_define_ats(
    name = "samsung_jit_ats",
    backend = "samsung",
    dont_register = SAMSUNG_DONT_REGISTER,
    mode = "jit",
    soc_models = SAMSUNG_SOC_MODELS,
)

litert_define_ats(
    name = "samsung_aot_ats",
    aot_shard_count = 32,
    aot_tags = [
        "manual",
        "notap",
    ],
    backend = "samsung",
    dont_register = SAMSUNG_DONT_REGISTER,
    mode = "aot",
    soc_models = SAMSUNG_SOC_MODELS,
)

SAMSUNG_MODELS_DONT_REGISTER = [
    "whisper_tiny_decoder",
    "hf_all_minilm_l6_v2",
    "hf_mobilevit_small",
]

litert_define_ats(
    name = "samsung_models_jit_ats",
    backend = "samsung",
    do_register = ["ExtraModel"],
    dont_register = SAMSUNG_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    mode = "jit",
    soc_models = SAMSUNG_SOC_MODELS,
)

XNNPACK_MACOS_DONT_REGISTER = XNNPACK_DONT_REGISTER + [
    "Conv2d.*f16",  # XNNPACK delegate at ToT does not yet support f16 Conv2d on macOS
    "BatchMatmul.*f16",  # XNNPACK delegate at ToT does not yet support f16 BatchMatmul on macOS
    "FullyConnected.*f16",  # XNNPACK delegate at ToT does not yet support f16 FullyConnected on macOS
    # Explicit ExtraModel exclusions (unsupported by XNNPACK):
    "hf_all_minilm_l6_v2",
    "u2net_lite",
    "whisper_tiny_decoder",
    "yolo11n",
]

litert_define_ats(
    name = "cpu_macos_ats",
    backend = "cpu",
    dont_register = XNNPACK_MACOS_DONT_REGISTER,
    extra_flags = [
        "--data_seed=42",
    ],
    platform = "macos",
)

litert_define_ats(
    name = "ynnpack_cpu_macos_ats",
    backend = "cpu",
    dont_register = YNNPACK_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
    ],
    platform = "macos",
)

litert_define_ats(
    name = "cpu_windows_ats",
    backend = "cpu",
    dont_register = XNNPACK_DONT_REGISTER,
    extra_flags = [
        "--max_ms_per_test=2000",
    ],
    platform = "windows",
)

litert_define_ats(
    name = "ynnpack_cpu_windows_ats",
    backend = "cpu",
    dont_register = YNNPACK_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--max_ms_per_test=2000",
    ],
    platform = "windows",
)

litert_define_ats(
    name = "builtin_cpu_windows_ats",
    backend = "cpu",
    dont_register = BUILTIN_DONT_REGISTER + ["CompositeOp"],
    extra_flags = BUILTIN_EXTRA_FLAGS + [
        "--max_ms_per_test=2000",
    ],
    platform = "windows",
)

litert_define_ats(
    name = "metal_macos_ats",
    backend = "metal",
    dont_register = [
        "Binary.*i32",
        "Comparison.*f32",  # Metal executes f32 graphs in FP16 precision, rounding close f32 inputs to equal under kExact
        "OneHot",
        "LogSoftmax",
        "Transpose.*[(]1d_",
        "Transpose.*[(][1-8]d_(f32|i1|i4|i8|u8|i16|u16|i32|u32|i64|u64)<",
        "FullyConnected",
        "BatchMatmul",
        "tfl[.]prelu",
        # TODO(b/593534502): Re-enable once ML Drift GPU supports quantized LeakyRelu (i8/i16).
        "tfl[.]leaky_relu.*_(i8|i16)<",
        # TODO(b/593574470): Re-enable once ML Drift GPU IR path supports ADD_N delegation.
        "tfl[.]add_n",
        # TODO(b/593574368): Re-enable once ML Drift GPU AddConstInput supports kTfLiteUInt32 (ABSL_CHECK crash).
        "tfl[.]right_shift",
        "tfl[.]arg_min",  # ML Drift GPU does not support ArgMin
        "tfl[.]arg_max.*f32",  # ML Drift GPU executes f32 ArgMax in FP16 precision, causing tie-break mismatches under kExact
        "tfl[.]quantize[{][^}]*[}]([(][1-8]d_(i8|i16)<|.*->[(][1-8]d_i16<)",  # ML Drift GPU Quantize does not support i8/i16 input or i16 output
        # TODO(b/593803245): Re-enable once ML Drift GPU FP32->INT8 Quantize meets bucket tolerance.
        "tfl[.]quantize.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i8<",
        "tfl[.]cast.*[(][1-8]d_f32<[^>]*>[)]->[(][1-8]d_i32<",  # ML Drift GPU executes f32 Cast in FP16 precision, truncating before i32 conversion under kExact
        # TODO(b/593802692): Re-enable once ML Drift GPU on PowerVR (Pixel 10/11) fixes INT32->INT8 Cast mismatches.
        "tfl[.]cast.*[(][1-8]d_i32<[^>]*>[)]->[(][1-8]d_i8<",
        "tfl[.]zeros_like",
        "tfl[.]relu_0_to_1",
        "tfl[.]floor_div",
        "tfl[.]floor[{]",
        "tfl[.]ceil",
        "tfl[.]round",
        "tfl[.]expand_dims",  # ML Drift GPU does not support ExpandDims
        "tfl[.]squeeze",  # ML Drift GPU does not support Squeeze
        "tfl[.]broadcast_to",  # ML Drift GPU does not support BroadcastTo
        "tfl[.]tile.*_i16<",  # ML Drift GPU Tile does not support INT16
        "tfl[.]tile.*f32",  # ML Drift GPU executes f32 Tile in FP16 precision, failing kExact byte comparison
        "tfl[.]reverse_v2.*f32",  # ML Drift GPU executes f32 ReverseV2 in FP16 precision, failing kExact byte comparison
        # TODO(b/593793471): Re-enable once ML Drift GPU fixes 2D/3D quantized ReverseV2 (i8/i16) mismatches (see also b/590004220).
        "tfl[.]reverse_v2.*[(][23]d_(i8|i16)<",
        # TODO(b/595243667): Re-enable once ML Drift GPU supports 2D-index Gather, GatherNd, shrink_axis_mask=1 StridedSlice, and FP32 Gather/StridedSlice under kExact.
        "tfl[.]gather[{].*,2d_i32_cst",
        "tfl[.]gather[{].*f32",
        "tfl[.]gather_nd",
        "tfl[.]strided_slice.*shrink_axis_mask=1",
        "tfl[.]strided_slice.*f32",
        # TODO(b/595280761): Re-enable once ML Drift GPU supports INT16 Unpack, quantized Split/SplitV, and FP32 Pack/Unpack/Split/SplitV under kExact.
        "tfl[.]pack[{].*f32",
        "tfl[.]unpack[{].*f32",
        "tfl[.]unpack[{].*_i16<",
        "tfl[.]split[{]",
        "tfl[.]split_v",
        "tfl[.]pad_v2.*f32",  # ML Drift GPU executes f32 Padv2 in FP16 precision, failing kExact byte comparison
        # TODO(b/594077382): Re-enable once ML Drift GPU Padv2 uses constant_values instead of 0 for INT8.
        "tfl[.]pad_v2.*_i8<",
        # TODO(b/594076959): Re-enable once ML Drift GPU Padv2 supports or cleanly rejects INT16 constant_values without aborting.
        "tfl[.]pad_v2.*_i16<",
        "tfl[.]mirror_pad.*f32",  # ML Drift GPU executes f32 MirrorPad in FP16 precision, failing kExact byte comparison
        # TODO(b/568341769): Re-enable once ML Drift GPU delegates support SYMMETRIC MirrorPad.
        "tfl[.]mirror_pad[{]mode=SYMMETRIC[}]",
        "5d",
        "6d",
        "7d",
        "8d",
        "Swiglu.*3d_f(16|32)<(?!1x)",  # Metal accelerator does not support SwiGLU with batch > 1
        "QkvNormRope.*4d_f(16|32)<(?!1x)",  # Metal accelerator does not support QkvNormRope with batch > 1
        "SelectV2",
        "tfl[.]slice[{]",
        "RuntimeBmm.*(i4|i8)",  # Metal odml.runtime_bmm quantized external_weights expects RHS pre-swizzled by odml.cache_update
        "MoeExperts",  # ML Drift Metal delegate expects tfl.custom "moe" with 4D OHWI weights rather than shlo.composite "odml.moe_experts"
        "scaled_dot_product_attention",
        "Dequantize.*(i8|u8|i4)",  # ML Drift Metal does not support per-channel Dequantize, lacks INT4 Buffer2TensorConverter, and does not apply affine dequantization on quantized graph inputs
    ],
    extra_flags = [
        "--data_seed=42",
    ],
    platform = "macos",
)

litert_define_ats(
    name = "webgpu_macos_ats",
    backend = "webgpu",
    dont_register = WEBGPU_BASE_DONT_REGISTER + WEBGPU_MACOS_OVERRIDES,
    extra_flags = [
        "--data_seed=42",
    ],
    platform = "macos",
)

litert_define_ats(
    name = "webgpu_windows_ats",
    backend = "webgpu",
    dont_register = WEBGPU_BASE_DONT_REGISTER + WEBGPU_WINDOWS_OVERRIDES,
    extra_flags = [
        "--data_seed=42",
        "--max_ms_per_test=2000",
    ],
    platform = "windows",
)

litert_define_ats(
    name = "cpu_macos_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = XNNPACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "macos",
)

litert_define_ats(
    name = "ynnpack_cpu_macos_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = YNNPACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "macos",
)

litert_define_ats(
    name = "ynnpack_fallback_cpu_macos_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = YNNPACK_FALLBACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--cpu_hint_fully_delegated=false",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "macos",
)

litert_define_ats(
    name = "builtin_cpu_macos_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = BUILTIN_MODELS_DONT_REGISTER,
    extra_flags = [
        "--cpu_kernel_mode=builtin",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "macos",
)

litert_define_ats(
    name = "cpu_windows_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = XNNPACK_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "windows",
)

litert_define_ats(
    name = "ynnpack_cpu_windows_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = YNNPACK_MODELS_DONT_REGISTER + YNNPACK_WINDOWS_MODELS_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "windows",
)

litert_define_ats(
    name = "ynnpack_fallback_cpu_windows_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = YNNPACK_FALLBACK_MODELS_DONT_REGISTER + YNNPACK_FALLBACK_WINDOWS_MODELS_DONT_REGISTER,
    extra_flags = [
        "--enable_ynnpack=true",
        "--cpu_hint_fully_delegated=false",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "windows",
)

litert_define_ats(
    name = "builtin_cpu_windows_models_ats",
    backend = "cpu",
    do_register = ["ExtraModel"],
    dont_register = BUILTIN_MODELS_DONT_REGISTER,
    extra_flags = [
        "--cpu_kernel_mode=builtin",
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "windows",
)

litert_define_ats(
    name = "metal_macos_models_ats",
    backend = "metal",
    do_register = ["ExtraModel"],
    dont_register = GPU_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "macos",
)

litert_define_ats(
    name = "webgpu_macos_models_ats",
    backend = "webgpu",
    do_register = ["ExtraModel"],
    dont_register = GPU_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "macos",
)

litert_define_ats(
    name = "webgpu_windows_models_ats",
    backend = "webgpu",
    do_register = ["ExtraModel"],
    dont_register = GPU_MODELS_DONT_REGISTER,
    extra_flags = [
        "--iters_per_test=10",
        "--max_ms_per_test=20000",
    ],
    extra_models = ["https://storage.googleapis.com/litert/ats_models.tar.gz"],  # copybara:comment_replace extra_models = CLASSICAL_ALL_MODELS,
    platform = "windows",
)

# SOURCE CODES #####################################################################################

# Note: The `litert_test` target below (`ats`) is the base test binary executed directly on the host
# machine. In contrast, the `litert_define_ats` targets defined above generate test
# suites that wrap this binary and execute it on-device.
litert_test(
    name = "ats",
    srcs = ["ats.cc"],
    args = ["--dont_register=" + p for p in XNNPACK_DONT_REGISTER],
    copts = commandline_flag_copts(),
    linkstatic = True,
    no_main = True,
    target_compatible_with = select({
        "//litert:windows": if_oss(["@platforms//:incompatible"]),
        "//conditions:default": [],
    }),
    ungrte = if_oss(True, False),
    use_sys_malloc = True,
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        ":register_buffer_aliasing",
        ":register_composite_ops",
        ":register_single_ops",
        ":register_transformer_layer",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_detail",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ] + select({
        # On Windows (PE/COFF, no weak symbols), cpu_registry defines a strong
        # nullptr fallback for LiteRtStaticLinkedAcceleratorYnnpackDef unless
        # litert_enable_ynnpack is set (via ynnpack_platform_data), which then
        # links ynnpack_accelerator through cpu_registry.
        "//litert:windows": [],
        "//conditions:default": [
            "//litert/runtime/accelerators/ynnpack:ynnpack_accelerator",  # buildcleaner: keep
        ],
    }),
)

# Like `ats` above, `ynnpack_ats` is executed directly on the host machine with
# YNNPACK enabled, whereas `ynnpack_cpu_ats` and `ynnpack_cpu_macos_ats` above
# wrap `ats` for on-device and macOS execution.
litert_test(
    name = "ynnpack_ats",
    srcs = ["ats.cc"],
    args = [
        "--enable_ynnpack=true",
    ] + ["--dont_register=" + p for p in YNNPACK_DONT_REGISTER],
    copts = commandline_flag_copts(),
    linkstatic = True,
    no_main = True,
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    ungrte = if_oss(True, False),
    use_sys_malloc = True,
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        ":register_buffer_aliasing",
        ":register_composite_ops",
        ":register_single_ops",
        ":register_transformer_layer",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_detail",
        "//litert/runtime/accelerators/ynnpack:ynnpack_accelerator",  # buildcleaner: keep
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

# Like `ats` above, `builtin_ats` is executed directly on the host machine, but
# with the TFLite built-in CPU kernels instead of XNNPACK. `builtin_cpu_ats`
# above wraps `ats` for on-device execution.
litert_test(
    name = "builtin_ats",
    srcs = ["ats.cc"],
    args = BUILTIN_EXTRA_FLAGS + ["--dont_register=" + p for p in BUILTIN_DONT_REGISTER],
    copts = commandline_flag_copts(),
    linkstatic = True,
    no_main = True,
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    ungrte = if_oss(True, False),
    use_sys_malloc = True,
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        ":register_buffer_aliasing",
        ":register_composite_ops",
        ":register_single_ops",
        ":register_transformer_layer",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_detail",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "register_single_ops",
    testonly = True,
    srcs = ["register_single_ops.cc"],
    hdrs = ["register_single_ops.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register_activations",
        ":register_arg_min_max",
        ":register_arithmetic_ops",
        ":register_batch_matmul",
        ":register_binary_broadcast",
        ":register_binary_no_bcast",
        ":register_comparison",
        ":register_concatenation",
        ":register_conv_2d",
        ":register_depthwise_conv_2d",
        ":register_dequantize",
        ":register_fully_connected",
        ":register_indexing",
        ":register_logical_bitwise",
        ":register_max_pool_unpool_2d",
        ":register_mean",
        ":register_one_hot",
        ":register_pack_split",
        ":register_pad",
        ":register_pooling",
        ":register_quantize_cast",
        ":register_reduction",
        ":register_reshape",
        ":register_select_v2",
        ":register_shape_manip",
        ":register_slice",
        ":register_softmax",
        ":register_transpose",
        ":register_unary",
    ],
)

cc_library(
    name = "register_composite_ops",
    testonly = True,
    srcs = ["register_composite_ops.cc"],
    hdrs = ["register_composite_ops.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register_cache_update_sdpa_transposed",
        ":register_group_norm",
        ":register_layer_norm",
        ":register_moe_experts",
        ":register_qkv_norm_rope",
        ":register_rms_norm",
        ":register_rope",
        ":register_runtime_bmm",
        ":register_sdpa",
        ":register_sdpa_transposed",
        ":register_swiglu",
        ":register_tfl_moe",
    ],
)

cc_library(
    name = "register_max_pool_unpool_2d",
    testonly = True,
    srcs = ["register_max_pool_unpool_2d.cc"],
    hdrs = ["register_max_pool_unpool_2d.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:max_pool_unpool_2d",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_batch_matmul",
    testonly = True,
    srcs = ["register_batch_matmul.cc"],
    hdrs = ["register_batch_matmul.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:batch_matmul",
        "//litert/test/generators:common",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_binary_broadcast",
    testonly = True,
    srcs = ["register_binary_broadcast.cc"],
    hdrs = ["register_binary_broadcast.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:binary_broadcast",
        "//litert/test/generators:common",
        "//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "register_binary_no_bcast",
    testonly = True,
    srcs = ["register_binary_no_bcast.cc"],
    hdrs = ["register_binary_no_bcast.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:binary_no_bcast",
        "//litert/test/generators:common",
        "//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "register_comparison",
    testonly = True,
    srcs = ["register_comparison.cc"],
    hdrs = ["register_comparison.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:comparison",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_concatenation",
    testonly = True,
    srcs = ["register_concatenation.cc"],
    hdrs = ["register_concatenation.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:concatenation",
        "//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "register_conv_2d",
    testonly = True,
    srcs = ["register_conv_2d.cc"],
    hdrs = ["register_conv_2d.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:conv_2d",
        "//tflite/schema:schema_fbs",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_depthwise_conv_2d",
    testonly = True,
    srcs = ["register_depthwise_conv_2d.cc"],
    hdrs = ["register_depthwise_conv_2d.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:depthwise_conv_2d",
        "//tflite/schema:schema_fbs",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_dequantize",
    testonly = True,
    srcs = ["register_dequantize.cc"],
    hdrs = ["register_dequantize.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:dequantize",
        "//tensor:datatypes",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_fully_connected",
    testonly = True,
    srcs = ["register_fully_connected.cc"],
    hdrs = ["register_fully_connected.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:fully_connected",
        "//tensor:arithmetic_graph",
        "//tensor:datatypes",
        "//tflite/schema:schema_fbs",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_mean",
    testonly = True,
    srcs = ["register_mean.cc"],
    hdrs = ["register_mean.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:mean",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_one_hot",
    testonly = True,
    srcs = ["register_one_hot.cc"],
    hdrs = ["register_one_hot.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:one_hot",
    ],
)

cc_library(
    name = "register_pad",
    testonly = True,
    srcs = ["register_pad.cc"],
    hdrs = ["register_pad.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:pad",
        "//tflite/converter/schema:schema_fbs",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_pooling",
    testonly = True,
    srcs = ["register_pooling.cc"],
    hdrs = ["register_pooling.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:pooling",
        "//tflite/schema:schema_fbs",
    ],
)

cc_library(
    name = "register_reduction",
    testonly = True,
    srcs = ["register_reduction.cc"],
    hdrs = ["register_reduction.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:reduction",
    ],
)

cc_library(
    name = "register_reshape",
    testonly = True,
    srcs = ["register_reshape.cc"],
    hdrs = ["register_reshape.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:reshape",
    ],
)

cc_library(
    name = "register_activations",
    testonly = True,
    srcs = ["register_activations.cc"],
    hdrs = ["register_activations.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:activations",
        "//litert/test/generators:common",
    ],
)

cc_library(
    name = "register_arithmetic_ops",
    testonly = True,
    srcs = ["register_arithmetic_ops.cc"],
    hdrs = ["register_arithmetic_ops.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:arithmetic_ops",
        "//litert/test/generators:common",
    ],
)

cc_library(
    name = "register_arg_min_max",
    testonly = True,
    srcs = ["register_arg_min_max.cc"],
    hdrs = ["register_arg_min_max.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:arg_min_max",
        "//litert/test/generators:common",
    ],
)

cc_library(
    name = "register_indexing",
    testonly = True,
    srcs = ["register_indexing.cc"],
    hdrs = ["register_indexing.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:indexing",
    ],
)

cc_library(
    name = "register_logical_bitwise",
    testonly = True,
    srcs = ["register_logical_bitwise.cc"],
    hdrs = ["register_logical_bitwise.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/test/generators:common",
        "//litert/test/generators:logical_bitwise",
    ],
)

cc_library(
    name = "register_pack_split",
    testonly = True,
    srcs = ["register_pack_split.cc"],
    hdrs = ["register_pack_split.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:pack_split",
    ],
)

cc_library(
    name = "register_quantize_cast",
    testonly = True,
    srcs = ["register_quantize_cast.cc"],
    hdrs = ["register_quantize_cast.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:quantize_cast",
    ],
)

cc_library(
    name = "register_shape_manip",
    testonly = True,
    srcs = ["register_shape_manip.cc"],
    hdrs = ["register_shape_manip.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:shape_manip",
    ],
)

cc_library(
    name = "register_group_norm",
    testonly = True,
    srcs = ["register_group_norm.cc"],
    hdrs = ["register_group_norm.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:group_norm",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_layer_norm",
    testonly = True,
    srcs = ["register_layer_norm.cc"],
    hdrs = ["register_layer_norm.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:layer_norm",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_moe_experts",
    testonly = True,
    srcs = ["register_moe_experts.cc"],
    hdrs = ["register_moe_experts.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:moe_experts",
        "//tensor:datatypes",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_tfl_moe",
    testonly = True,
    srcs = ["register_tfl_moe.cc"],
    hdrs = ["register_tfl_moe.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:tfl_moe",
        "//tensor:datatypes",
        "//tflite/types:half",
        "@com_google_absl//absl/flags:flag",
    ],
)

cc_library(
    name = "register_qkv_norm_rope",
    testonly = True,
    srcs = ["register_qkv_norm_rope.cc"],
    hdrs = ["register_qkv_norm_rope.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:qkv_norm_rope",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_rms_norm",
    testonly = True,
    srcs = ["register_rms_norm.cc"],
    hdrs = ["register_rms_norm.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:rms_norm",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_rope",
    testonly = True,
    srcs = ["register_rope.cc"],
    hdrs = ["register_rope.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:rope",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_runtime_bmm",
    testonly = True,
    srcs = ["register_runtime_bmm.cc"],
    hdrs = ["register_runtime_bmm.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:runtime_bmm",
        "//tensor:datatypes",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_sdpa",
    testonly = True,
    srcs = ["register_sdpa.cc"],
    hdrs = ["register_sdpa.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:sdpa",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_sdpa_transposed",
    testonly = True,
    srcs = ["register_sdpa_transposed.cc"],
    hdrs = ["register_sdpa_transposed.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:sdpa_transposed",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_cache_update_sdpa_transposed",
    testonly = True,
    srcs = ["register_cache_update_sdpa_transposed.cc"],
    hdrs = ["register_cache_update_sdpa_transposed.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:cache_update_sdpa_transposed",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_swiglu",
    testonly = True,
    srcs = ["register_swiglu.cc"],
    hdrs = ["register_swiglu.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:swiglu",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_slice",
    testonly = True,
    srcs = ["register_slice.cc"],
    hdrs = ["register_slice.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:slice",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_select_v2",
    testonly = True,
    srcs = ["register_select_v2.cc"],
    hdrs = ["register_select_v2.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:select_v2",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_softmax",
    testonly = True,
    srcs = ["register_softmax.cc"],
    hdrs = ["register_softmax.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:softmax",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_buffer_aliasing",
    testonly = True,
    srcs = ["register_buffer_aliasing.cc"],
    hdrs = ["register_buffer_aliasing.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:buffer_aliasing",
        "//litert/test/generators:common",
    ],
)

cc_library(
    name = "register_transformer_layer",
    testonly = True,
    srcs = ["register_transformer_layer.cc"],
    hdrs = ["register_transformer_layer.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:transformer_layer",
    ],
)

cc_library(
    name = "register_transpose",
    testonly = True,
    srcs = ["register_transpose.cc"],
    hdrs = ["register_transpose.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:transpose",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "register_unary",
    testonly = True,
    srcs = ["register_unary.cc"],
    hdrs = ["register_unary.h"],
    copts = commandline_flag_copts(),
    deps = [
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_op_code",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:unary",
        "//tflite/types:half",
    ],
)

cc_library(
    name = "configure",
    testonly = True,
    srcs = ["configure.cc"],
    hdrs = ["configure.h"],
    copts = commandline_flag_copts() + [
        "-DINCLUDE_QUALCOMM_COMPILE_FLAGS",
        "-DINCLUDE_QUALCOMM_RUNTIME_FLAGS",
        "-DINCLUDE_MEDIATEK_COMPILE_FLAGS",
        "-DINCLUDE_MEDIATEK_RUNTIME_FLAGS",
        "-DINCLUDE_SAMSUNG_COMPILE_FLAGS",
        "-DINCLUDE_SAMSUNG_RUNTIME_FLAGS",
    ],
    deps = [
        ":common",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/c/options:litert_cpu_options",
        "//litert/cc:litert_common",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_rng",
        "//litert/cc/options:litert_apple_coreai_options",
        "//litert/cc/options:litert_arm_vulkan_ml_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc/options:litert_mediatek_options",
        "//litert/cc/options:litert_qualcomm_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/compiler/plugin:compiler_plugin",
        "//litert/core:filesystem_testonly",
        "//litert/core/model:model_load",
        "//litert/core/model:model_serialize",
        "//litert/tools/flags/vendors:apple_coreai_flags",
        "//litert/tools/flags/vendors:arm_vulkan_ml_flags",
        "//litert/tools/flags/vendors:mediatek_flags",
        "//litert/tools/flags/vendors:qualcomm_flags",
        "//litert/tools/flags/vendors:samsung_flags",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "executor",
    testonly = True,
    hdrs = ["executor.h"],
    deps = [
        ":inference_capture",
        "//litert/c:litert_common",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_environment_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_model",
        "//litert/cc:litert_options",
        "//litert/cc:litert_tensor_buffer",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/test:simple_buffer",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "register",
    testonly = True,
    hdrs = ["register.h"],
    deps = [
        ":common",
        ":configure",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_rng",
        "//litert/core:filesystem",
        "//litert/test/generators",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "executor_test",
    srcs = ["executor_test.cc"],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":executor",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/core/model",
        "//litert/test:matchers",
        "//litert/test:simple_buffer",
        "//litert/test/generators:graph_helpers",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "inference_fixture",
    testonly = True,
    hdrs = ["inference_fixture.h"],
    deps = [
        ":common",
        ":configure",
        ":executor",
        ":inference_capture",
        ":register",
        "//litert/c:litert_common",
        "//litert/c/internal:litert_logging",
        "//litert/cc:litert_element_type",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/core/model",
        "//litert/test:matchers_oss",
        "//litert/test:rng_fixture_oss",
        "//litert/test:simple_buffer",
        "//litert/test/generators:common",
        "//tflite/types:half",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "compile_fixture",
    testonly = True,
    hdrs = ["compile_fixture.h"],
    deps = [
        ":capture_common",
        ":common",
        ":compile_capture",
        ":configure",
        ":register",
        "//litert/c/internal:litert_logging",
        "//litert/cc/internal:litert_c_types_printing",
        "//litert/compiler/plugin:compiler_plugin",
        "//litert/core:filesystem_testonly",
        "//litert/core/model",
        "//litert/test:matchers_oss",
        "//litert/test/generators:common",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

litert_device_test(
    name = "executor_test_npu",
    srcs = ["executor_test.cc"],
    backend_id = "qualcomm",
    data = ["//litert/test:testdata/simple_model.tflite"],
    defines = ["_TEST_NPU"],
    deps = [
        ":executor",
        "//litert/c:litert_op_code",
        "//litert/cc:litert_buffer_ref",
        "//litert/cc:litert_common",
        "//litert/cc:litert_environment",
        "//litert/cc:litert_options",
        "//litert/core/model",
        "//litert/test:matchers",
        "//litert/test:simple_buffer",
        "//litert/test/generators:graph_helpers",
        "//tflite/schema:schema_fbs",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "check_ats",
    srcs = ["check_ats.cc"],
    args = [
        "--dont_register=add.*i32",  # XNNPACK does not support int32 add
    ],
    copts = commandline_flag_copts(),
    data = [
        "//litert/test:testdata/simple_add_dynamic_shape.tflite",
        "//litert/test:testdata/simple_model.tflite",
        "//litert/vendors/examples:example_dispatch_so",
        "//litert/vendors/examples:example_plugin_so_data",
    ],
    # Re-enable sans once test libs can be linked in a sans friendly way.
    tags = [
        "noasan",
        "nomsan",
        "nosan",
        "notsan",
    ],
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":common",
        ":compile_fixture",
        ":configure",
        ":executor",
        ":inference_fixture",
        ":register",
        "//litert/c:litert_common",
        "//litert/c:litert_model_types",
        "//litert/c:litert_op_code",
        "//litert/c/options:litert_gpu_options",
        "//litert/cc:litert_expected",
        "//litert/cc:litert_macros",
        "//litert/cc:litert_options",
        "//litert/cc/internal:litert_detail",
        "//litert/cc/internal:litert_rng",
        "//litert/cc/options:litert_apple_coreai_options",
        "//litert/cc/options:litert_gpu_options",
        "//litert/cc/options:litert_samsung_options",
        "//litert/core:filesystem",
        "//litert/core/model",
        "//litert/core/model:model_load",
        "//litert/core/util:flatbuffer_tools",
        "//litert/test:common",
        "//litert/test:simple_buffer",
        "//litert/test/generators",
        "//litert/test/generators:common",
        "//litert/test/generators:reference_evaluator",
        "//litert/tools/flags/vendors:apple_coreai_flags",
        "//tflite/schema:schema_fbs",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:reflection",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "inference_capture",
    testonly = True,
    hdrs = ["inference_capture.h"],
    deps = [
        ":capture_common",
        ":common",
        ":print",
        "//litert/cc/internal:litert_detail",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "inference_capture_test",
    srcs = ["inference_capture_test.cc"],
    deps = [
        ":inference_capture",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "common",
    testonly = True,
    hdrs = ["common.h"],
    deps = [
        "//litert/c:litert_op_code",
        "//litert/core/model",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_library(
    name = "print",
    testonly = True,
    hdrs = ["print.h"],
    deps = [
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "print_test",
    srcs = ["print_test.cc"],
    deps = [
        ":print",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "compile_capture",
    testonly = True,
    hdrs = ["compile_capture.h"],
    deps = [
        ":capture_common",
        ":common",
        ":print",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "compile_capture_test",
    srcs = ["compile_capture_test.cc"],
    deps = [
        ":common",
        ":compile_capture",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "register_test",
    srcs = ["register_test.cc"],
    copts = commandline_flag_copts(),
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":common",
        ":configure",
        ":register",
        "//litert/cc:litert_expected",
        "//litert/cc/internal:litert_detail",
        "//litert/test/generators:common",
        "//litert/test/generators:pad",
        "//tflite/types:half",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

cc_test(
    name = "register_ops_contract_test",
    srcs = ["register_ops_contract_test.cc"],
    copts = commandline_flag_copts(),
    target_compatible_with = select({
        "//litert:windows": ["@platforms//:incompatible"],
        "//conditions:default": [],
    }),
    deps = [
        ":common",
        ":compile_fixture",
        ":configure",
        ":inference_fixture",
        ":register_buffer_aliasing",
        ":register_composite_ops",
        ":register_single_ops",
        "//litert/c:litert_op_code",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "capture_common",
    testonly = True,
    hdrs = ["capture_common.h"],
    deps = [
        ":common",
        ":configure",
        ":print",
        "//litert/c:litert_any",
        "//litert/cc/internal:litert_compiled_model_next",
        "//litert/core/model",
        "@com_google_absl//absl/strings:str_format",
    ],
)

# copybara:uncomment_begin(google-only)
# # GUITAR WORKFLOWS #################################################################################
#
# ANDROID_ATS_GUITAR_TARGETS = [
#     ":gpu_ats_remote",
#     ":cpu_ats_remote",
#     ":ynnpack_cpu_ats_remote",
#     ":builtin_cpu_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_pixel_6",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_mh_guitar_test(
#                 dimension_model = "pixel 6",
#                 targets = ANDROID_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_pixel_9",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_9_mh_guitar_test(
#                 targets = ANDROID_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# PIXEL_10_ATS_GUITAR_TARGETS = ANDROID_ATS_GUITAR_TARGETS + [
#     # TODO(b/587492128): Re-enable once Pixel 10 Tachyon 1s output-fence timeout
#     # and post-timeout SIGSEGV are resolved.
#     # ":google_tensor_g5_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_pixel_10",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_mh_guitar_test(
#                 dimension_model = "pixel 10",
#                 targets = PIXEL_10_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# PIXEL_11_ATS_GUITAR_TARGETS = ANDROID_ATS_GUITAR_TARGETS + [
#     ":google_tensor_g6_jit_ats_remote",
#     ":google_tensor_g6_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_pixel_11",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_mh_guitar_test(
#                 dimension_model = "pixel 11",
#                 targets = PIXEL_11_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# QUALCOMM_S22_ATS_GUITAR_TARGETS = ANDROID_ATS_GUITAR_TARGETS + [
#     ":qualcomm_sm8450_jit_ats_remote",
#     ":qualcomm_sm8450_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_qualcomm_s22",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_qualcomm_mh_guitar_test(
#                 dimension_model = "regex:sm-s901u|sm-s901u1|sm-s906u1|sm-s908u1",
#                 targets = QUALCOMM_S22_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# QUALCOMM_S24_ATS_GUITAR_TARGETS = ANDROID_ATS_GUITAR_TARGETS + [
#     ":qualcomm_sm8650_jit_ats_remote",
#     ":qualcomm_sm8650_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_qualcomm_s24",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_qualcomm_mh_guitar_test(
#                 targets = QUALCOMM_S24_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# QUALCOMM_S26_ATS_GUITAR_TARGETS = ANDROID_ATS_GUITAR_TARGETS + [
#     ":qualcomm_sm8850_jit_ats_remote",
#     ":qualcomm_sm8850_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_qualcomm_s26",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_qualcomm_mh_guitar_test(
#                 dimension_model = "regex:sm-s942u1|sm-s947u1|sm-s948u1",
#                 targets = QUALCOMM_S26_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_exynos_s24",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_exynos_mh_guitar_test(
#                 dimension_hardware = "s5e9945",
#                 targets = ANDROID_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# MEDIATEK_MT6989_ATS_GUITAR_TARGETS = ANDROID_ATS_GUITAR_TARGETS + [
#     ":mediatek_mt6989_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_mediatek_mt6989",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_mediatek_mh_guitar_test(
#                 dimension_hardware = "mt6989",
#                 targets = MEDIATEK_MT6989_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_mediatek_mt6877",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_mediatek_mh_guitar_test(
#                 dimension_hardware = "mt6877",
#                 targets = ANDROID_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_mediatek_mt6855",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_mediatek_mh_guitar_test(
#                 dimension_hardware = "mt6855",
#                 targets = [
#                     # TODO(b/576191432): Re-enable :gpu_ats_remote on MediaTek MT6855 (PowerVR BXM-8-256) once OpenCL driver workarounds land.
#                     ":cpu_ats_remote",
#                     ":ynnpack_cpu_ats_remote",
#                     ":builtin_cpu_ats_remote",
#                 ],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# MACOS_ATS_GUITAR_TARGETS = [
#     ":metal_macos_ats_remote",
#     ":webgpu_macos_ats_remote",
#     ":cpu_macos_ats_remote",
#     ":ynnpack_cpu_macos_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_macos",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_macos_mh_guitar_test(
#                 targets = MACOS_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# WINDOWS_ATS_GUITAR_TARGETS = [
#     ":webgpu_windows_ats_remote",
#     ":cpu_windows_ats_remote",
#     ":ynnpack_cpu_windows_ats_remote",
#     ":builtin_cpu_windows_ats_remote",
# ]
#
# # Acer Predator PH16-73: Intel Core Ultra 9 275HX, NVIDIA GeForce RTX 5090 Laptop GPU.
# WINDOWS_PREDATOR_CORE_ULTRA9_275HX_RTX5090_DIMENSIONS = {
#     "model": "Predator PH16-73",
# }
#
# # Dell XPS 14 DA14260: Intel Core Ultra X7 358H (Panther Lake), Intel Arc B390 integrated GPU.
# WINDOWS_XPS14_CORE_ULTRA_X7_358H_ARC_B390_DIMENSIONS = {
#     "model": "XPS 14 DA14260",
# }
#
# # ASUS ProArt PX13 HN7306EAC: AMD Ryzen AI Max+ 395, AMD Radeon 8060S integrated GPU.
# WINDOWS_PROART_RYZEN_AI_MAX395_RADEON_8060S_DIMENSIONS = {
#     "model": "ProArt PX13 HN7306EAC",
# }
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_windows_predator_core_ultra9_275hx_rtx5090",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_windows_mh_guitar_test(
#                 dimension_model = WINDOWS_PREDATOR_CORE_ULTRA9_275HX_RTX5090_DIMENSIONS["model"],
#                 targets = WINDOWS_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# WINDOWS_XPS14_ATS_GUITAR_TARGETS = WINDOWS_ATS_GUITAR_TARGETS + [
#     ":intel_openvino_windows_ptl_jit_ats_remote",
#     ":intel_openvino_windows_ptl_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_windows_xps14_core_ultra_x7_358h_arc_b390",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_windows_mh_guitar_test(
#                 dimension_model = WINDOWS_XPS14_CORE_ULTRA_X7_358H_ARC_B390_DIMENSIONS["model"],
#                 # Match the 2 unheld XPS 14 devices in the lab so 6 targets do not
#                 # queue 4 idle shards against --start_timeout_sec=1800.
#                 shard_count = 2,
#                 targets = WINDOWS_XPS14_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_windows_proart_ryzen_ai_max395_radeon_8060s",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_windows_mh_guitar_test(
#                 dimension_model = WINDOWS_PROART_RYZEN_AI_MAX395_RADEON_8060S_DIMENSIONS["model"],
#                 targets = WINDOWS_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# ANDROID_ATS_MODELS_GUITAR_TARGETS = [
#     ":gpu_models_ats_remote",
#     ":cpu_models_ats_remote",
#     ":ynnpack_cpu_models_ats_remote",
#     ":ynnpack_fallback_cpu_models_ats_remote",
#     ":builtin_cpu_models_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_pixel_6",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = "pixel 6",
#                 targets = ANDROID_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "pixel_6",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_pixel_9",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_9_mh_guitar_test(
#                 name = "model_tests",
#                 targets = ANDROID_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "pixel_9",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_pixel_10",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_pixel_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = "pixel 10",
#                 targets = ANDROID_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "pixel_10",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# PIXEL_11_ATS_MODELS_GUITAR_TARGETS = ANDROID_ATS_MODELS_GUITAR_TARGETS + [
#     ":google_tensor_models_g6_jit_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_pixel_11",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 name = "compile_models",
#                 soc_key = "g6",
#                 targets = [":google_tensor_models_g6_compile_ats"],
#             ),
#             litert_pixel_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = "pixel 11",
#                 targets = PIXEL_11_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_pixel_mh_guitar_test(
#                 name = "aot_model_tests",
#                 dimension_model = "pixel 11",
#                 envs = ["COMPILE_SPONGE_ID={compile_models.sponge_invocation_id}"],
#                 extra_args = [
#                     "--file_aot_models={}".format(litert_aot_models_cns_glob("g6")),
#                 ],
#                 targets = [":google_tensor_models_g6_aot_ats_remote"],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "pixel_11",
#             ),
#             litert_perfgate_upload_guitar_test(
#                 name = "upload_aot_results",
#                 device = "pixel_11",
#                 deps = ["aot_model_tests"],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# QUALCOMM_S22_DIMENSION_MODEL = "regex:sm-s901u|sm-s901u1|sm-s906u1|sm-s908u1"
#
# QUALCOMM_S22_ATS_MODELS_GUITAR_TARGETS = ANDROID_ATS_MODELS_GUITAR_TARGETS + [
#     ":qualcomm_models_sm8450_jit_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_qualcomm_s22",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 name = "compile_models",
#                 soc_key = "sm8450",
#                 targets = [":qualcomm_models_sm8450_compile_ats"],
#             ),
#             litert_qualcomm_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = QUALCOMM_S22_DIMENSION_MODEL,
#                 targets = QUALCOMM_S22_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_qualcomm_mh_guitar_test(
#                 name = "aot_model_tests",
#                 dimension_model = QUALCOMM_S22_DIMENSION_MODEL,
#                 envs = ["COMPILE_SPONGE_ID={compile_models.sponge_invocation_id}"],
#                 extra_args = [
#                     "--file_aot_models={}".format(litert_aot_models_cns_glob("sm8450")),
#                 ],
#                 targets = [":qualcomm_models_sm8450_aot_ats_remote"],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "qualcomm_s22",
#             ),
#             litert_perfgate_upload_guitar_test(
#                 name = "upload_aot_results",
#                 device = "qualcomm_s22",
#                 deps = ["aot_model_tests"],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# QUALCOMM_S24_ATS_MODELS_GUITAR_TARGETS = ANDROID_ATS_MODELS_GUITAR_TARGETS + [
#     ":qualcomm_models_sm8650_jit_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_qualcomm_s24",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 name = "compile_models",
#                 soc_key = "sm8650",
#                 targets = [":qualcomm_models_sm8650_compile_ats"],
#             ),
#             litert_qualcomm_mh_guitar_test(
#                 name = "model_tests",
#                 targets = QUALCOMM_S24_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_qualcomm_mh_guitar_test(
#                 name = "aot_model_tests",
#                 envs = ["COMPILE_SPONGE_ID={compile_models.sponge_invocation_id}"],
#                 extra_args = [
#                     "--file_aot_models={}".format(litert_aot_models_cns_glob("sm8650")),
#                 ],
#                 targets = [":qualcomm_models_sm8650_aot_ats_remote"],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "qualcomm_s24",
#             ),
#             litert_perfgate_upload_guitar_test(
#                 name = "upload_aot_results",
#                 device = "qualcomm_s24",
#                 deps = ["aot_model_tests"],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# QUALCOMM_S26_DIMENSION_MODEL = "regex:sm-s942u1|sm-s947u1|sm-s948u1"
#
# QUALCOMM_S26_ATS_MODELS_GUITAR_TARGETS = ANDROID_ATS_MODELS_GUITAR_TARGETS + [
#     ":qualcomm_models_sm8850_jit_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_qualcomm_s26",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 name = "compile_models",
#                 soc_key = "sm8850",
#                 targets = [":qualcomm_models_sm8850_compile_ats"],
#             ),
#             litert_qualcomm_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = QUALCOMM_S26_DIMENSION_MODEL,
#                 targets = QUALCOMM_S26_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_qualcomm_mh_guitar_test(
#                 name = "aot_model_tests",
#                 dimension_model = QUALCOMM_S26_DIMENSION_MODEL,
#                 envs = ["COMPILE_SPONGE_ID={compile_models.sponge_invocation_id}"],
#                 extra_args = [
#                     "--file_aot_models={}".format(litert_aot_models_cns_glob("sm8850")),
#                 ],
#                 targets = [":qualcomm_models_sm8850_aot_ats_remote"],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "qualcomm_s26",
#             ),
#             litert_perfgate_upload_guitar_test(
#                 name = "upload_aot_results",
#                 device = "qualcomm_s26",
#                 deps = ["aot_model_tests"],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_exynos_s24",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_exynos_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_hardware = "s5e9945",
#                 targets = ANDROID_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "exynos_s24",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_mediatek_mt6989",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 name = "compile_models",
#                 soc_key = "mt6989",
#                 targets = [":mediatek_models_mt6989_compile_ats"],
#             ),
#             litert_mediatek_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_hardware = "mt6989",
#                 targets = ANDROID_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_mediatek_mh_guitar_test(
#                 name = "aot_model_tests",
#                 dimension_hardware = "mt6989",
#                 envs = ["COMPILE_SPONGE_ID={compile_models.sponge_invocation_id}"],
#                 extra_args = [
#                     "--file_aot_models={}".format(litert_aot_models_cns_glob("mt6989")),
#                 ],
#                 targets = [":mediatek_models_mt6989_aot_ats_remote"],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "mediatek_mt6989",
#             ),
#             litert_perfgate_upload_guitar_test(
#                 name = "upload_aot_results",
#                 device = "mediatek_mt6989",
#                 deps = ["aot_model_tests"],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_mediatek_mt6877",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_mediatek_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_hardware = "mt6877",
#                 targets = ANDROID_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "mediatek_mt6877",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_mediatek_mt6855",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_mediatek_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_hardware = "mt6855",
#                 targets = [
#                     # TODO(b/576191432): Re-enable :gpu_models_ats_remote on MediaTek MT6855 (PowerVR BXM-8-256) once OpenCL driver workarounds land.
#                     ":cpu_models_ats_remote",
#                     ":ynnpack_cpu_models_ats_remote",
#                     ":ynnpack_fallback_cpu_models_ats_remote",
#                     ":builtin_cpu_models_ats_remote",
#                 ],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "mediatek_mt6855",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# MACOS_ATS_MODELS_GUITAR_TARGETS = [
#     ":metal_macos_models_ats_remote",
#     ":webgpu_macos_models_ats_remote",
#     ":cpu_macos_models_ats_remote",
#     ":ynnpack_cpu_macos_models_ats_remote",
#     ":ynnpack_fallback_cpu_macos_models_ats_remote",
#     ":builtin_cpu_macos_models_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_macos",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_macos_mh_guitar_test(
#                 name = "model_tests",
#                 targets = MACOS_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "macos",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# WINDOWS_ATS_MODELS_GUITAR_TARGETS = [
#     ":webgpu_windows_models_ats_remote",
#     ":cpu_windows_models_ats_remote",
#     ":ynnpack_cpu_windows_models_ats_remote",
#     ":ynnpack_fallback_cpu_windows_models_ats_remote",
#     ":builtin_cpu_windows_models_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_windows_predator_core_ultra9_275hx_rtx5090",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_windows_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = WINDOWS_PREDATOR_CORE_ULTRA9_275HX_RTX5090_DIMENSIONS["model"],
#                 # Run targets sequentially in 1 shard to avoid staging 5 concurrent ~20.8 GB
#                 # CLASSICAL_ALL_MODELS job directories on ai-edge-eval-host-1 and queueing on the
#                 # single Predator PH16-73 device.
#                 shard_count = 1,
#                 targets = WINDOWS_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "windows_predator_core_ultra9_275hx_rtx5090",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# WINDOWS_XPS14_ATS_MODELS_GUITAR_TARGETS = WINDOWS_ATS_MODELS_GUITAR_TARGETS + [
#     ":intel_openvino_windows_models_ptl_jit_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_windows_xps14_core_ultra_x7_358h_arc_b390",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 name = "compile_models",
#                 cns_base_dir = AI_EDGE_POSTSUBMIT_ATS_AOT_CNS_TMP_DIR,
#                 soc_key = "ptl",
#                 targets = [":intel_openvino_models_ptl_compile_ats"],
#             ),
#             litert_windows_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = WINDOWS_XPS14_CORE_ULTRA_X7_358H_ARC_B390_DIMENSIONS["model"],
#                 # Keep above intel_openvino_windows_models_ptl_jit_ats_remote's
#                 # 7200s job timeout (1800s allocation + 5400s execution).
#                 per_target_time_limit_secs = 7500,
#                 # Match the 2 unheld XPS 14 devices in the lab so the ~57m
#                 # OpenVINO NPU run cannot starve sibling shards past their 1800s
#                 # allocation timeout or stage 6 concurrent ~20.8 GB jobs.
#                 shard_count = 2,
#                 targets = WINDOWS_XPS14_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_windows_mh_guitar_test(
#                 name = "aot_model_tests",
#                 dimension_model = WINDOWS_XPS14_CORE_ULTRA_X7_358H_ARC_B390_DIMENSIONS["model"],
#                 # Wait for model_tests as well so aot_model_tests does not contend
#                 # for the 2 XPS 14 devices or stage a 3rd ~20.8 GB CLASSICAL_ALL_MODELS
#                 # job directory on ai-edge-eval-host-1.
#                 envs = [
#                     "COMPILE_SPONGE_ID={compile_models.sponge_invocation_id}",
#                     "MODEL_TESTS_SPONGE_ID={model_tests.sponge_invocation_id}",
#                 ],
#                 extra_args = [
#                     "--file_aot_models={}".format(
#                         litert_aot_models_cns_glob(
#                             "ptl",
#                             cns_base_dir = AI_EDGE_POSTSUBMIT_ATS_AOT_CNS_TMP_DIR,
#                         ),
#                     ),
#                 ],
#                 # Leave 300s headroom above Mobile Harness --job_timeout_sec=3600.
#                 per_target_time_limit_secs = 3900,
#                 shard_count = 1,
#                 targets = [":intel_openvino_windows_models_ptl_aot_ats_remote"],
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "windows_xps14_core_ultra_x7_358h_arc_b390",
#             ),
#             litert_perfgate_upload_guitar_test(
#                 name = "upload_aot_results",
#                 device = "windows_xps14_core_ultra_x7_358h_arc_b390",
#                 deps = ["aot_model_tests"],
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_windows_proart_ryzen_ai_max395_radeon_8060s",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_windows_mh_guitar_test(
#                 name = "model_tests",
#                 dimension_model = WINDOWS_PROART_RYZEN_AI_MAX395_RADEON_8060S_DIMENSIONS["model"],
#                 # Run targets sequentially in 1 shard to avoid staging 5 concurrent ~20.8 GB
#                 # CLASSICAL_ALL_MODELS job directories on ai-edge-eval-host-1 and queueing on the
#                 # single ProArt PX13 HN7306EAC device.
#                 shard_count = 1,
#                 targets = WINDOWS_ATS_MODELS_GUITAR_TARGETS,
#             ),
#             litert_perfgate_upload_guitar_test(
#                 device = "windows_proart_ryzen_ai_max395_radeon_8060s",
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# NPU_AOT_ATS_GUITAR_TARGETS = [
#     ":google_tensor_compile_ats",
#     ":qualcomm_compile_ats",
#     ":mediatek_compile_ats",
#     ":intel_openvino_compile_ats",
#     ":apple_coreai_compile_ats",
#     ":example_compile_ats",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_npu_aot",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_npu_aot_guitar_test(
#                 targets = NPU_AOT_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# NPU_AOT_ATS_MODELS_GUITAR_TARGETS = [
#     ":google_tensor_models_compile_ats",
#     ":qualcomm_models_compile_ats",
#     ":mediatek_models_compile_ats",
#     ":intel_openvino_models_compile_ats",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_models_guitar_npu_aot",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_models_aot_compile_guitar_test(
#                 targets = NPU_AOT_ATS_MODELS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
#
# INTEL_OPENVINO_PTL_ATS_GUITAR_TARGETS = [
#     ":intel_openvino_ptl_jit_ats_remote",
#     ":intel_openvino_ptl_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_intel_openvino_ptl",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_intel_openvino_mh_guitar_test(
#                 targets = INTEL_OPENVINO_PTL_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
#     # OpenVINO targets are only built for android_x86_64.
#     validation_test_tags = ["not_build:arm"],
# )
#
# APPLE_COREAI_ATS_GUITAR_TARGETS = [
#     ":apple_coreai_apple_silicon_aot_ats_remote",
# ]
#
# guitar_workflow_test(
#     name = "litert_ats_guitar_apple_coreai",
#     # This flag is required by guitar::update_culprit_finding_config and shard_count.
#     extract_deps = True,
#     integration_test = guitar.IntegrationTest(
#         tests = [
#             litert_macos_mh_guitar_test(
#                 targets = APPLE_COREAI_ATS_GUITAR_TARGETS,
#             ),
#         ],
#     ),
#     tags = [
#         "external",
#         "guitar",
#         "manual",
#         "notap",
#     ],
# )
# copybara:uncomment_end
