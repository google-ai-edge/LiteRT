// simple_add_dynamic_shape.mlir with a signature: "serving_default" adds its
// inputs "arg0" and "arg1", whose batch size is dynamic, into "output".
// Convert with:
//   tf_tfl_translate --input-mlir simple_add_dynamic_shape_signature.mlir \
//     --o=simple_add_dynamic_shape_signature.tflite
module attributes {tf_saved_model.semantics} {
func.func @main(%arg0: tensor<?x128x4xf32> {tf_saved_model.index_path = ["arg0"]}, %arg1: tensor<?x128x4xf32> {tf_saved_model.index_path = ["arg1"]}) -> (tensor<?x128x4xf32> {tf_saved_model.index_path = ["output"]}) attributes {tf.entry_function = {inputs = "arg0,arg1", outputs = "output"}, tf_saved_model.exported_names = ["serving_default"]} {
  %0 = tfl.add %arg0, %arg1 {fused_activation_function = "NONE"} : tensor<?x128x4xf32>
  return %0 : tensor<?x128x4xf32>
}
}
