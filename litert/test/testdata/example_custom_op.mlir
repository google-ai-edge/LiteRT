module {
  func.func @main(%x: tensor<1x8x8x3xf32>) -> tensor<1x8x8x3xf32> {
    %out = "tfl.custom"(%x) {custom_code = "ExampleCustomOp", custom_option = #tfl<const_bytes: "0x616C7068610001070100000000000000010000000000000001000000000000009A9999999999B93F0F092701">} : (tensor<1x8x8x3xf32>) -> tensor<1x8x8x3xf32>
    func.return %out : tensor<1x8x8x3xf32>
  }
}
