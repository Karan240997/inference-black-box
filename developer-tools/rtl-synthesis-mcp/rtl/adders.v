// Two combinational implementations of an eight-bit unsigned adder with carry out.
module add_operator(input [7:0] a, b, output [8:0] sum);
    assign sum = {1'b0, a} + {1'b0, b};
endmodule

module add_ripple(input [7:0] a, b, output [8:0] sum);
    wire [8:0] carry;
    assign carry[0] = 1'b0;
    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : stage
            wire propagate = a[i] ^ b[i];
            assign sum[i] = propagate ^ carry[i];
            assign carry[i+1] = (a[i] & b[i]) | (propagate & carry[i]);
        end
    endgenerate
    assign sum[8] = carry[8];
endmodule
