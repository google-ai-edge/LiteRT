// Test model for ComputeMagicNumberOverrides(): a main function with two
// composite ops whose shapes use the magic numbers 131 and 4099.
//   - "odml.rms_norm": its decomposition slices with size [1, 131, 4]. (The
//     body is not a real RMS norm; only the shape parameter matters.)
//   - "odml.cache_update": its attribute `cache_size` is 2 * 4099.
// Convert with:
//   tf_tfl_translate --input-mlir magic_number_composite.mlir \
//     --o=magic_number_composite.tflite
module {

func.func @main(%arg0: tensor<1x131x8xf32>, %arg1: tensor<8xf32>) -> tensor<1x131x8xf32> {
  %0 = stablehlo.composite "odml.rms_norm" %arg0, %arg1 {composite_attributes = {epsilon = 9.99999997E-7 : f32}, decomposition = @odml.rms_norm.impl} : (tensor<1x131x8xf32>, tensor<8xf32>) -> tensor<1x131x8xf32>
  %1 = stablehlo.composite "odml.cache_update" %0 {composite_attributes = {cache_size = 8198 : i64}, decomposition = @odml.cache_update.impl} : (tensor<1x131x8xf32>) -> tensor<1x131x8xf32>
  return %1 : tensor<1x131x8xf32>
}

func.func @odml.rms_norm.impl(%arg0: tensor<1x131x8xf32>, %arg1: tensor<8xf32>) -> tensor<1x131x8xf32> {
    %0 = "tfl.pseudo_const"() <{value = dense<[0, 0, 0]> : tensor<3xi32>}> : () -> tensor<3xi32>
    %1 = "tfl.pseudo_const"() <{value = dense<[1, 131, 4]> : tensor<3xi32>}> : () -> tensor<3xi32>
    %2 = "tfl.slice"(%arg0, %0, %1) : (tensor<1x131x8xf32>, tensor<3xi32>, tensor<3xi32>) -> tensor<1x131x4xf32>
    %3 = "tfl.concatenation"(%2, %2) <{axis = 2 : i32, fused_activation_function = "NONE"}> : (tensor<1x131x4xf32>, tensor<1x131x4xf32>) -> tensor<1x131x8xf32>
    %4 = tfl.mul(%3, %arg1) <{fused_activation_function = "NONE"}> : (tensor<1x131x8xf32>, tensor<8xf32>) -> tensor<1x131x8xf32>
    return %4 : tensor<1x131x8xf32>
  }

func.func @odml.cache_update.impl(%arg0: tensor<1x131x8xf32>) -> tensor<1x131x8xf32> {
    %0 = tfl.add %arg0, %arg0 {fused_activation_function = "NONE"} : tensor<1x131x8xf32>
    return %0 : tensor<1x131x8xf32>
  }
}
