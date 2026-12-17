// Test model for magic numbers in composite ops: signature "serving_default"
// with two composite ops whose shapes use the magic numbers 131 and 4099.
//   - "odml.rms_norm": its decomposition slices with size [1, 131, 4]. (The
//     body is not a real RMS norm; only the shape parameter matters.)
//   - "odml.cache_update": its attribute `cache_size` is 2 * 4099.
// Convert with:
//   tf_tfl_translate --input-mlir magic_number_composite.mlir \
//     --o=magic_number_composite.tflite
module attributes {tf_saved_model.semantics} {

func.func @main(%arg0: tensor<1x131x8xf32> {tf_saved_model.index_path = ["x"]}, %arg1: tensor<8xf32> {tf_saved_model.index_path = ["scale"]}) -> (tensor<1x131x8xf32> {tf_saved_model.index_path = ["y"]}) attributes {tf.entry_function = {inputs = "x,scale", outputs = "y"}, tf_saved_model.exported_names = ["serving_default"]} {
  %0 = stablehlo.composite "odml.rms_norm" %arg0, %arg1 {composite_attributes = {epsilon = 9.99999997E-7 : f32}, decomposition = @odml.rms_norm.impl} : (tensor<1x131x8xf32>, tensor<8xf32>) -> tensor<1x131x8xf32>
  %1 = stablehlo.composite "odml.cache_update" %0 {composite_attributes = {cache_size = 8198 : i64}, decomposition = @odml.cache_update.impl} : (tensor<1x131x8xf32>) -> tensor<1x131x8xf32>
  return %1 : tensor<1x131x8xf32>
}

func.func private @odml.rms_norm.impl(%arg0: tensor<1x131x8xf32>, %arg1: tensor<8xf32>) -> tensor<1x131x8xf32> {
    %0 = "tfl.pseudo_const"() <{value = dense<[0, 0, 0]> : tensor<3xi32>}> : () -> tensor<3xi32>
    %1 = "tfl.pseudo_const"() <{value = dense<[1, 131, 4]> : tensor<3xi32>}> : () -> tensor<3xi32>
    %2 = "tfl.slice"(%arg0, %0, %1) : (tensor<1x131x8xf32>, tensor<3xi32>, tensor<3xi32>) -> tensor<1x131x4xf32>
    %3 = "tfl.concatenation"(%2, %2) <{axis = 2 : i32, fused_activation_function = "NONE"}> : (tensor<1x131x4xf32>, tensor<1x131x4xf32>) -> tensor<1x131x8xf32>
    %4 = tfl.mul(%3, %arg1) <{fused_activation_function = "NONE"}> : (tensor<1x131x8xf32>, tensor<8xf32>) -> tensor<1x131x8xf32>
    return %4 : tensor<1x131x8xf32>
  }

func.func private @odml.cache_update.impl(%arg0: tensor<1x131x8xf32>) -> tensor<1x131x8xf32> {
    %0 = tfl.add %arg0, %arg0 {fused_activation_function = "NONE"} : tensor<1x131x8xf32>
    return %0 : tensor<1x131x8xf32>
  }
}
