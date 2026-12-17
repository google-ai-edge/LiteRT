// A model with one custom operator, litert_custom_scale, that computes
// output = alpha * input. The custom options are the FlexBuffer map
// {"alpha": 2.5}, with alpha stored as a 32-bit float.
//
// custom_scale.tflite is generated from this file with:
//   flatbuffer_translate -mlir-to-tflite-flatbuffer custom_scale.mlir \
//       -o custom_scale.tflite
module {
  func.func @main(%x: tensor<1x2x3x5xf32>) -> tensor<1x2x3x5xf32> {
    %out = "tfl.custom"(%x) {custom_code = "litert_custom_scale", custom_option = #tfl<const_bytes: "0x616C706861000107010000000100000001000000000020400E052601">} : (tensor<1x2x3x5xf32>) -> tensor<1x2x3x5xf32>
    func.return %out : tensor<1x2x3x5xf32>
  }
}
