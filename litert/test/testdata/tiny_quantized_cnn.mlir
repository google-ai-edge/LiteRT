module {
func.func @main(%arg0: tensor<1x16x16x3x!quant.uniform<i8:f32, 0.0078125:-1>>) -> tensor<1x4x!quant.uniform<i8:f32, 0.05>> {
  %conv_w = "tfl.pseudo_qconst"() {qtype = tensor<8x3x3x3x!quant.uniform<i8<-127:127>:f32, 0.01>>, value = dense<1> : tensor<8x3x3x3xi8>} : () -> tensor<8x3x3x3x!quant.uniform<i8<-127:127>:f32, 0.01>>
  %conv_b = "tfl.pseudo_qconst"() {qtype = tensor<8x!quant.uniform<i32:f32, 7.8125E-5>>, value = dense<0> : tensor<8xi32>} : () -> tensor<8x!quant.uniform<i32:f32, 7.8125E-5>>
  %conv = "tfl.conv_2d"(%arg0, %conv_w, %conv_b) {dilation_h_factor = 1 : i32, dilation_w_factor = 1 : i32, fused_activation_function = "RELU", padding = "SAME", stride_h = 2 : i32, stride_w = 2 : i32} : (tensor<1x16x16x3x!quant.uniform<i8:f32, 0.0078125:-1>>, tensor<8x3x3x3x!quant.uniform<i8<-127:127>:f32, 0.01>>, tensor<8x!quant.uniform<i32:f32, 7.8125E-5>>) -> tensor<1x8x8x8x!quant.uniform<i8:f32, 0.02:-128>>
  %dw_w = "tfl.pseudo_qconst"() {qtype = tensor<1x3x3x8x!quant.uniform<i8<-127:127>:f32, 0.01>>, value = dense<1> : tensor<1x3x3x8xi8>} : () -> tensor<1x3x3x8x!quant.uniform<i8<-127:127>:f32, 0.01>>
  %dw_b = "tfl.pseudo_qconst"() {qtype = tensor<8x!quant.uniform<i32:f32, 2.0E-4>>, value = dense<0> : tensor<8xi32>} : () -> tensor<8x!quant.uniform<i32:f32, 2.0E-4>>
  %dw = "tfl.depthwise_conv_2d"(%conv, %dw_w, %dw_b) {depth_multiplier = 1 : i32, dilation_h_factor = 1 : i32, dilation_w_factor = 1 : i32, fused_activation_function = "RELU", padding = "SAME", stride_h = 1 : i32, stride_w = 1 : i32} : (tensor<1x8x8x8x!quant.uniform<i8:f32, 0.02:-128>>, tensor<1x3x3x8x!quant.uniform<i8<-127:127>:f32, 0.01>>, tensor<8x!quant.uniform<i32:f32, 2.0E-4>>) -> tensor<1x8x8x8x!quant.uniform<i8:f32, 0.02:-128>>
  %pool = "tfl.max_pool_2d"(%dw) {filter_height = 2 : i32, filter_width = 2 : i32, fused_activation_function = "NONE", padding = "VALID", stride_h = 2 : i32, stride_w = 2 : i32} : (tensor<1x8x8x8x!quant.uniform<i8:f32, 0.02:-128>>) -> tensor<1x4x4x8x!quant.uniform<i8:f32, 0.02:-128>>
  %shape = "tfl.pseudo_const"() {value = dense<[1, 128]> : tensor<2xi32>} : () -> tensor<2xi32>
  %flat = "tfl.reshape"(%pool, %shape) : (tensor<1x4x4x8x!quant.uniform<i8:f32, 0.02:-128>>, tensor<2xi32>) -> tensor<1x128x!quant.uniform<i8:f32, 0.02:-128>>
  %fc_w = "tfl.pseudo_qconst"() {qtype = tensor<4x128x!quant.uniform<i8<-127:127>:f32, 0.01>>, value = dense<1> : tensor<4x128xi8>} : () -> tensor<4x128x!quant.uniform<i8<-127:127>:f32, 0.01>>
  %fc_b = "tfl.pseudo_qconst"() {qtype = tensor<4x!quant.uniform<i32:f32, 2.0E-4>>, value = dense<0> : tensor<4xi32>} : () -> tensor<4x!quant.uniform<i32:f32, 2.0E-4>>
  %fc = "tfl.fully_connected"(%flat, %fc_w, %fc_b) {fused_activation_function = "NONE", keep_num_dims = false, weights_format = "DEFAULT"} : (tensor<1x128x!quant.uniform<i8:f32, 0.02:-128>>, tensor<4x128x!quant.uniform<i8<-127:127>:f32, 0.01>>, tensor<4x!quant.uniform<i32:f32, 2.0E-4>>) -> tensor<1x4x!quant.uniform<i8:f32, 0.05>>
  return %fc : tensor<1x4x!quant.uniform<i8:f32, 0.05>>
}
}
