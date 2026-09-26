package de.lundlucenany9.llm;

import jcuda.Pointer;
import jcuda.driver.CUdeviceptr;
import jcuda.driver.CUfunction;
import jcuda.driver.CUmodule;
import jcuda.driver.JCudaDriver;

final class CudaKernels {

    private static final String KERNELS_PTX = """
            .version 6.0
            .target sm_50
            .address_size 64

            .visible .entry argmax_rows(
                .param .u32 argmax_rows_count,
                .param .u32 argmax_columns,
                .param .u64 argmax_input,
                .param .u64 argmax_output
            )
            {
                .reg .pred %p;
                .reg .b32 %r<8>;
                .reg .b64 %rd<6>;
                .reg .f32 %f<5>;

                ld.param.u32 %r1, [argmax_rows_count];
                ld.param.u32 %r2, [argmax_columns];
                ld.param.u64 %rd1, [argmax_input];
                ld.param.u64 %rd2, [argmax_output];

                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                setp.ge.u32 %p, %r3, %r1;
                @%p bra ARGMAX_DONE;

                mul.lo.u32 %r6, %r3, %r2;
                mul.wide.u32 %rd3, %r6, 4;
                add.u64 %rd4, %rd1, %rd3;
                ld.global.f32 %f1, [%rd4];

                mov.f32 %f2, 0f3F800000;
                mov.f32 %f3, 0f00000000;
                mov.u32 %r7, 0;
                mov.u32 %r6, 1;

            ARGMAX_LOOP:
                setp.ge.u32 %p, %r6, %r2;
                @%p bra ARGMAX_STORE;

                mul.wide.u32 %rd5, %r6, 4;
                add.u64 %rd5, %rd4, %rd5;
                ld.global.f32 %f4, [%rd5];

                setp.gt.f32 %p, %f4, %f1;
                selp.f32 %f1, %f4, %f1, %p;
                selp.f32 %f3, %f2, %f3, %p;
                selp.u32 %r7, %r6, %r7, %p;

                add.f32 %f2, %f2, 0f3F800000;
                add.u32 %r6, %r6, 1;
                bra ARGMAX_LOOP;

            ARGMAX_STORE:
                mul.wide.u32 %rd3, %r3, 4;
                add.u64 %rd3, %rd2, %rd3;
                st.global.u32 [%rd3], %r7;

            ARGMAX_DONE:
                ret;
            }

            .visible .entry transpose(
                .param .u32 transpose_rows,
                .param .u32 transpose_columns,
                .param .u64 transpose_input,
                .param .u64 transpose_output
            )
            {
                .reg .pred %p;
                .reg .b32 %r<9>;
                .reg .b64 %rd<6>;
                .reg .f32 %f<2>;
                ld.param.u32 %r1, [transpose_rows];
                ld.param.u32 %r2, [transpose_columns];
                ld.param.u64 %rd1, [transpose_input];
                ld.param.u64 %rd2, [transpose_output];

                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                mul.lo.u32 %r6, %r1, %r2;
                setp.ge.u32 %p, %r3, %r6;
                @%p bra DONE_TRANSPOSE;

                div.u32 %r7, %r3, %r2;
                rem.u32 %r8, %r3, %r2;
                mul.lo.u32 %r6, %r7, %r2;
                add.u32 %r6, %r6, %r8;
                mul.wide.u32 %rd3, %r6, 4;
                add.u64 %rd4, %rd1, %rd3;

                mul.lo.u32 %r6, %r8, %r1;
                add.u32 %r6, %r6, %r7;
                mul.wide.u32 %rd5, %r6, 4;
                add.u64 %rd5, %rd2, %rd5;

                ld.global.f32 %f1, [%rd4];
                st.global.f32 [%rd5], %f1;
            DONE_TRANSPOSE:
                ret;
            }

            .visible .entry softmax_rows(
                .param .u32 softmax_rows_count,
                .param .u32 softmax_columns,
                .param .u64 softmax_input,
                .param .u64 softmax_output
            )
            {
                .reg .pred %p<4>;
                .reg .b32 %r<8>;
                .reg .b64 %rd<8>;
                .reg .f32 %f<6>;

                ld.param.u32 %r1, [softmax_rows_count];
                ld.param.u32 %r2, [softmax_columns];
                ld.param.u64 %rd1, [softmax_input];
                ld.param.u64 %rd2, [softmax_output];

                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                setp.ge.u32 %p1, %r3, %r1;
                @%p1 bra DONE_SOFTMAX;

                mul.lo.u32 %r6, %r3, %r2;
                mul.wide.u32 %rd3, %r6, 4;
                add.u64 %rd4, %rd1, %rd3;
                add.u64 %rd5, %rd2, %rd3;

                ld.global.f32 %f1, [%rd4];
                mov.u32 %r7, 1;
                setp.ge.u32 %p2, %r7, %r2;
                @%p2 bra MAX_DONE;
            MAX_LOOP:
                mul.wide.u32 %rd6, %r7, 4;
                add.u64 %rd6, %rd4, %rd6;
                ld.global.f32 %f2, [%rd6];
                max.f32 %f1, %f1, %f2;
                add.u32 %r7, %r7, 1;
                setp.lt.u32 %p2, %r7, %r2;
                @%p2 bra MAX_LOOP;
            MAX_DONE:

                mov.u32 %r7, 0;
                mov.f32 %f3, 0f00000000;
            EXP_LOOP:
                setp.ge.u32 %p3, %r7, %r2;
                @%p3 bra EXP_DONE;
                mul.wide.u32 %rd6, %r7, 4;
                add.u64 %rd6, %rd4, %rd6;
                ld.global.f32 %f4, [%rd6];
                sub.f32 %f4, %f4, %f1;
                mul.f32 %f4, %f4, 0f3FB8AA3B;
                ex2.approx.f32 %f4, %f4;
                add.f32 %f3, %f3, %f4;
                mul.wide.u32 %rd7, %r7, 4;
                add.u64 %rd7, %rd5, %rd7;
                st.global.f32 [%rd7], %f4;
                add.u32 %r7, %r7, 1;
                bra EXP_LOOP;
            EXP_DONE:

                mov.u32 %r7, 0;
            NORMALIZE_LOOP:
                setp.ge.u32 %p3, %r7, %r2;
                @%p3 bra DONE_SOFTMAX;
                mul.wide.u32 %rd6, %r7, 4;
                add.u64 %rd6, %rd5, %rd6;
                ld.global.f32 %f4, [%rd6];
                div.full.f32 %f4, %f4, %f3;
                st.global.f32 [%rd6], %f4;
                add.u32 %r7, %r7, 1;
                bra NORMALIZE_LOOP;
            DONE_SOFTMAX:
                ret;
            }

            .visible .entry softmax_backward(
                .param .u32 rows,
                .param .u32 cols,
                .param .u64 softmax_output,
                .param .u64 gradient,
                .param .u64 output
            )
            {
                .reg .pred %p<3>;
                .reg .b32 %r<7>;
                .reg .b64 %rd<8>;
                .reg .f32 %f<6>;

                ld.param.u32 %r1,[rows];
                ld.param.u32 %r2,[cols];
                ld.param.u64 %rd1,[softmax_output];
                ld.param.u64 %rd2,[gradient];
                ld.param.u64 %rd3,[output];

                mov.u32 %r3,%ctaid.x;
                mov.u32 %r4,%ntid.x;
                mov.u32 %r5,%tid.x;
                mad.lo.u32 %r3,%r3,%r4,%r5;
                setp.ge.u32 %p1,%r3,%r1;
                @%p1 bra SB_DONE;

                mov.f32 %f1,0f00000000;
                mov.u32 %r6,0;
            SB_DOT:
                setp.ge.u32 %p2,%r6,%r2;
                @%p2 bra SB_DOT_DONE;
                mul.lo.u32 %r4,%r3,%r2;
                add.u32 %r4,%r4,%r6;
                mul.wide.u32 %rd4,%r4,4;
                add.u64 %rd5,%rd1,%rd4;
                add.u64 %rd6,%rd2,%rd4;
                ld.global.f32 %f2,[%rd5];
                ld.global.f32 %f3,[%rd6];
                mul.f32 %f4,%f2,%f3;
                add.f32 %f1,%f1,%f4;
                add.u32 %r6,%r6,1;
                bra SB_DOT;
            SB_DOT_DONE:
                mov.u32 %r6,0;
            SB_WRITE:
                setp.ge.u32 %p2,%r6,%r2;
                @%p2 bra SB_DONE;
                mul.lo.u32 %r4,%r3,%r2;
                add.u32 %r4,%r4,%r6;
                mul.wide.u32 %rd4,%r4,4;
                add.u64 %rd5,%rd1,%rd4;
                add.u64 %rd6,%rd2,%rd4;
                add.u64 %rd7,%rd3,%rd4;
                ld.global.f32 %f2,[%rd5];
                ld.global.f32 %f3,[%rd6];
                sub.f32 %f3,%f3,%f1;
                mul.f32 %f3,%f3,%f2;
                st.global.f32 [%rd7],%f3;
                add.u32 %r6,%r6,1;
                bra SB_WRITE;
            SB_DONE:
                ret;
            }

            .visible .entry sum_rows(
                .param .u32 rows,.param .u32 cols,.param .u64 input,.param .u64 output)
            {
                .reg .pred %p; .reg .b32 %r<7>; .reg .b64 %rd<5>; .reg .f32 %f<3>;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.u64 %rd1,[input]; ld.param.u64 %rd2,[output];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                setp.ge.u32 %p,%r3,%r1; @%p bra SR_DONE;
                mov.f32 %f1,0f00000000; mov.u32 %r6,0;
            SR_LOOP: setp.ge.u32 %p,%r6,%r2; @%p bra SR_STORE;
                mul.lo.u32 %r5,%r3,%r2; add.u32 %r5,%r5,%r6; mul.wide.u32 %rd3,%r5,4; add.u64 %rd3,%rd1,%rd3;
                ld.global.f32 %f2,[%rd3]; add.f32 %f1,%f1,%f2; add.u32 %r6,%r6,1; bra SR_LOOP;
            SR_STORE: mul.wide.u32 %rd4,%r3,4; add.u64 %rd4,%rd2,%rd4; st.global.f32 [%rd4],%f1;
            SR_DONE: ret;
            }

            .visible .entry sum_columns(
                .param .u32 sum_columns_rows,
                .param .u32 sum_columns_columns,
                .param .u64 sum_columns_input,
                .param .u64 sum_columns_output
            )
            {
                .reg .pred %p;
                .reg .b32 %r<7>;
                .reg .b64 %rd<5>;
                .reg .f32 %f<3>;

                ld.param.u32 %r1, [sum_columns_rows];
                ld.param.u32 %r2, [sum_columns_columns];
                ld.param.u64 %rd1, [sum_columns_input];
                ld.param.u64 %rd2, [sum_columns_output];

                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                setp.ge.u32 %p, %r3, %r2;
                @%p bra DONE_SUM_COLUMNS;

                mov.f32 %f1, 0f00000000;
                mov.u32 %r6, 0;
            SUM_LOOP:
                setp.ge.u32 %p, %r6, %r1;
                @%p bra SUM_DONE;
                mul.lo.u32 %r5, %r6, %r2;
                add.u32 %r5, %r5, %r3;
                mul.wide.u32 %rd3, %r5, 4;
                add.u64 %rd3, %rd1, %rd3;
                ld.global.f32 %f2, [%rd3];
                add.f32 %f1, %f1, %f2;
                add.u32 %r6, %r6, 1;
                bra SUM_LOOP;
            SUM_DONE:
                mul.wide.u32 %rd4, %r3, 4;
                add.u64 %rd4, %rd2, %rd4;
                st.global.f32 [%rd4], %f1;

            DONE_SUM_COLUMNS:
                ret;
            }

            .visible .entry add_bias(
                .param .u32 add_bias_rows,
                .param .u32 add_bias_columns,
                .param .u64 add_bias_data,
                .param .u64 add_bias_bias
            )
            {
                .reg .pred %p;
                .reg .b32 %r<7>;
                .reg .b64 %rd<5>;
                .reg .f32 %f<3>;
                ld.param.u32 %r1, [add_bias_rows];
                ld.param.u32 %r2, [add_bias_columns];
                ld.param.u64 %rd1, [add_bias_data];
                ld.param.u64 %rd2, [add_bias_bias];
                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                mul.lo.u32 %r6, %r1, %r2;
                setp.ge.u32 %p, %r3, %r6;
                @%p bra DONE_ADD_BIAS;
                rem.u32 %r6, %r3, %r2;
                mul.wide.u32 %rd3, %r3, 4;
                add.u64 %rd3, %rd1, %rd3;
                mul.wide.u32 %rd4, %r6, 4;
                add.u64 %rd4, %rd2, %rd4;
                ld.global.f32 %f1, [%rd3];
                ld.global.f32 %f2, [%rd4];
                add.f32 %f1, %f1, %f2;
                st.global.f32 [%rd3], %f1;
            DONE_ADD_BIAS:
                ret;
            }

            .visible .entry scale(
                .param .u32 scale_n,
                .param .f32 scale_scalar,
                .param .u64 scale_data
            )
            {
                .reg .pred %p;
                .reg .b32 %r<5>;
                .reg .b64 %rd<3>;
                .reg .f32 %f<3>;
                ld.param.u32 %r1, [scale_n];
                ld.param.f32 %f1, [scale_scalar];
                ld.param.u64 %rd1, [scale_data];
                mov.u32 %r2, %ctaid.x;
                mov.u32 %r3, %ntid.x;
                mov.u32 %r4, %tid.x;
                mad.lo.u32 %r2, %r2, %r3, %r4;
                setp.ge.u32 %p, %r2, %r1;
                @%p bra DONE;
                mul.wide.u32 %rd2, %r2, 4;
                add.u64 %rd2, %rd1, %rd2;
                ld.global.f32 %f2, [%rd2];
                mul.f32 %f2, %f2, %f1;
                st.global.f32 [%rd2], %f2;
            DONE:
                ret;
            }

            .visible .entry binary_op(
                .param .u32 binary_n,
                .param .u64 binary_left,
                .param .u64 binary_right,
                .param .u32 binary_operation
            )
            {
                .reg .pred %p<4>;
                .reg .b32 %r<6>;
                .reg .b64 %rd<6>;
                .reg .f32 %f<3>;
                ld.param.u32 %r1, [binary_n];
                ld.param.u64 %rd1, [binary_left];
                ld.param.u64 %rd2, [binary_right];
                ld.param.u32 %r2, [binary_operation];
                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                setp.ge.u32 %p1, %r3, %r1;
                @%p1 bra DONE;
                mul.wide.u32 %rd3, %r3, 4;
                add.u64 %rd4, %rd1, %rd3;
                add.u64 %rd5, %rd2, %rd3;
                ld.global.f32 %f1, [%rd4];
                ld.global.f32 %f2, [%rd5];
                setp.eq.u32 %p2, %r2, 0;
                @%p2 add.f32 %f1, %f1, %f2;
                setp.eq.u32 %p3, %r2, 1;
                @%p3 sub.f32 %f1, %f1, %f2;
                setp.eq.u32 %p0, %r2, 2;
                @%p0 mul.f32 %f1, %f1, %f2;
                st.global.f32 [%rd4], %f1;
            DONE:
                ret;
            }

            .visible .entry unary_op(
                .param .u32 unary_n,
                .param .u64 unary_data,
                .param .u32 unary_operation
            )
            {
                .reg .pred %p<5>;
                .reg .b32 %r<6>;
                .reg .b64 %rd<3>;
                .reg .f32 %f<2>;
                ld.param.u32 %r1, [unary_n];
                ld.param.u64 %rd1, [unary_data];
                ld.param.u32 %r2, [unary_operation];
                mov.u32 %r3, %ctaid.x;
                mov.u32 %r4, %ntid.x;
                mov.u32 %r5, %tid.x;
                mad.lo.u32 %r3, %r3, %r4, %r5;
                setp.ge.u32 %p1, %r3, %r1;
                @%p1 bra DONE;
                mul.wide.u32 %rd2, %r3, 4;
                add.u64 %rd2, %rd1, %rd2;
                ld.global.f32 %f1, [%rd2];
                setp.eq.u32 %p2, %r2, 0;
                @%p2 sqrt.approx.f32 %f1, %f1;
                setp.eq.u32 %p3, %r2, 1;
                @%p3 mul.f32 %f1, %f1, 0f3FB8AA3B;
                @%p3 ex2.approx.f32 %f1, %f1;
                setp.eq.u32 %p4, %r2, 2;
                @%p4 lg2.approx.f32 %f1, %f1;
                @%p4 mul.f32 %f1, %f1, 0f3F317218;
                st.global.f32 [%rd2], %f1;
            DONE:
                ret;
            }

            .visible .entry gelu_forward(
                .param .u32 n, .param .u64 input, .param .u64 output)
            {
                .reg .pred %p; .reg .b32 %r<6>; .reg .b64 %rd<5>; .reg .f32 %f<8>;
                ld.param.u32 %r1,[n]; ld.param.u64 %rd1,[input]; ld.param.u64 %rd2,[output];
                mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.u32 %r2,%r2,%r3,%r4;
                setp.ge.u32 %p,%r2,%r1; @%p bra GF_DONE;
                mul.wide.u32 %rd3,%r2,4; add.u64 %rd4,%rd1,%rd3; add.u64 %rd3,%rd2,%rd3;
                ld.global.f32 %f1,[%rd4];
                mul.f32 %f2,%f1,%f1; mul.f32 %f3,%f2,%f1; mul.f32 %f3,%f3,0f3D372713;
                add.f32 %f4,%f1,%f3; mul.f32 %f4,%f4,0f3F4C422A; mul.f32 %f4,%f4,0f4038AA3B; ex2.approx.f32 %f4,%f4; sub.f32 %f5,%f4,0f3F800000; add.f32 %f6,%f4,0f3F800000; div.full.f32 %f4,%f5,%f6;
                add.f32 %f5,%f4,0f3F800000; mul.f32 %f5,%f5,0f3F000000; mul.f32 %f5,%f5,%f1;
                st.global.f32 [%rd3],%f5;
            GF_DONE: ret;
            }
            .visible .entry gelu_backward(
                .param .u32 n, .param .u64 input, .param .u64 gradient, .param .u64 output)
            {
                .reg .pred %p; .reg .b32 %r<6>; .reg .b64 %rd<8>; .reg .f32 %f<15>;
                ld.param.u32 %r1,[n]; ld.param.u64 %rd1,[input]; ld.param.u64 %rd2,[gradient]; ld.param.u64 %rd3,[output];
                mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.u32 %r2,%r2,%r3,%r4;
                setp.ge.u32 %p,%r2,%r1; @%p bra GB_DONE;
                mul.wide.u32 %rd4,%r2,4; add.u64 %rd5,%rd1,%rd4; add.u64 %rd6,%rd2,%rd4; add.u64 %rd4,%rd3,%rd4;
                ld.global.f32 %f1,[%rd5]; ld.global.f32 %f2,[%rd6];
                mul.f32 %f3,%f1,%f1;
                mul.f32 %f4,%f3,%f1;
                mul.f32 %f4,%f4,0f3D372713;
                add.f32 %f5,%f1,%f4;
                mul.f32 %f6,%f5,0f3F4C422A;
                mul.f32 %f6,%f6,0f4038AA3B;
                ex2.approx.f32 %f6,%f6;
                sub.f32 %f7,%f6,0f3F800000;
                add.f32 %f8,%f6,0f3F800000;
                div.full.f32 %f6,%f7,%f8;
                mul.f32 %f9,%f6,%f6;
                sub.f32 %f9,0f3F800000,%f9;
                mul.f32 %f10,%f3,0f3E095D4F;
                add.f32 %f10,%f10,0f3F800000;
                mul.f32 %f10,%f10,0f3F4C422A;
                mul.f32 %f11,%f1,%f9;
                mul.f32 %f11,%f11,%f10;
                mul.f32 %f11,%f11,0f3F000000;
                add.f32 %f12,%f6,0f3F800000;
                mul.f32 %f12,%f12,0f3F000000;
                add.f32 %f11,%f11,%f12;
                mul.f32 %f11,%f11,%f2;
                st.global.f32 [%rd4],%f11;
            GB_DONE: ret;
            }
            .visible .entry cross_entropy_forward(
                .param .u32 rows,.param .u32 cols,.param .u64 logits,.param .u64 targets,.param .u64 losses)
            {
                .reg .pred %p; .reg .b32 %r<9>; .reg .b64 %rd<8>; .reg .f32 %f<8>;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.u64 %rd1,[logits]; ld.param.u64 %rd2,[targets]; ld.param.u64 %rd3,[losses];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                setp.ge.u32 %p,%r3,%r1; @%p bra CEL_DONE;
                mul.lo.u32 %r6,%r3,%r2; mul.wide.u32 %rd4,%r6,4; add.u64 %rd5,%rd1,%rd4;
                ld.global.f32 %f1,[%rd5]; mov.u32 %r6,1;
            CEL_MAX: setp.ge.u32 %p,%r6,%r2; @%p bra CEL_MAX_DONE;
                mul.wide.u32 %rd6,%r6,4; add.u64 %rd6,%rd5,%rd6; ld.global.f32 %f2,[%rd6]; max.f32 %f1,%f1,%f2;
                add.u32 %r6,%r6,1; bra CEL_MAX;
            CEL_MAX_DONE: mov.f32 %f3,0f00000000; mov.u32 %r6,0;
            CEL_EXP: setp.ge.u32 %p,%r6,%r2; @%p bra CEL_EXP_DONE;
                mul.wide.u32 %rd6,%r6,4; add.u64 %rd6,%rd5,%rd6; ld.global.f32 %f2,[%rd6]; sub.f32 %f2,%f2,%f1; mul.f32 %f2,%f2,0f3FB8AA3B; ex2.approx.f32 %f2,%f2; add.f32 %f3,%f3,%f2;
                add.u32 %r6,%r6,1; bra CEL_EXP;
            CEL_EXP_DONE: lg2.approx.f32 %f4,%f3; mul.f32 %f4,%f4,0f3F317218; add.f32 %f4,%f4,%f1;
                mul.wide.u32 %rd6,%r3,4; add.u64 %rd6,%rd2,%rd6; ld.global.u32 %r7,[%rd6];
                mul.wide.u32 %rd6,%r7,4; add.u64 %rd6,%rd5,%rd6; ld.global.f32 %f5,[%rd6]; sub.f32 %f4,%f4,%f5;
                mul.wide.u32 %rd6,%r3,4; add.u64 %rd6,%rd3,%rd6; st.global.f32 [%rd6],%f4;
            CEL_DONE: ret;
            }

            .visible .entry cross_entropy_backward(
                .param .u32 rows,.param .u32 cols,.param .u64 logits,.param .u64 targets,.param .u64 gradient)
            {
                .reg .pred %p; .reg .b32 %r<10>; .reg .b64 %rd<8>; .reg .f32 %f<8>;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.u64 %rd1,[logits]; ld.param.u64 %rd2,[targets]; ld.param.u64 %rd3,[gradient];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                mul.lo.u32 %r6,%r1,%r2; setp.ge.u32 %p,%r3,%r6; @%p bra CEB_DONE;
                div.u32 %r7,%r3,%r2; rem.u32 %r8,%r3,%r2;
                mul.lo.u32 %r6,%r7,%r2; mul.wide.u32 %rd4,%r6,4; add.u64 %rd5,%rd1,%rd4; ld.global.f32 %f1,[%rd5];
                mov.u32 %r5,1;
            CEB_MAX: setp.ge.u32 %p,%r5,%r2; @%p bra CEB_MAX_DONE;
                mul.wide.u32 %rd6,%r5,4; add.u64 %rd6,%rd5,%rd6; ld.global.f32 %f2,[%rd6]; max.f32 %f1,%f1,%f2; add.u32 %r5,%r5,1; bra CEB_MAX;
            CEB_MAX_DONE: mov.f32 %f3,0f00000000; mov.u32 %r5,0;
            CEB_EXP: setp.ge.u32 %p,%r5,%r2; @%p bra CEB_EXP_DONE;
                mul.wide.u32 %rd6,%r5,4; add.u64 %rd6,%rd5,%rd6; ld.global.f32 %f2,[%rd6]; sub.f32 %f2,%f2,%f1; mul.f32 %f2,%f2,0f3FB8AA3B; ex2.approx.f32 %f2,%f2; add.f32 %f3,%f3,%f2; add.u32 %r5,%r5,1; bra CEB_EXP;
            CEB_EXP_DONE: mul.wide.u32 %rd6,%r7,4; add.u64 %rd6,%rd2,%rd6; ld.global.u32 %r9,[%rd6]; cvt.rn.f32.u32 %f4,%r1;
                mul.wide.u32 %rd6,%r3,4; add.u64 %rd6,%rd3,%rd6; mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r8; mul.wide.u32 %rd4,%r6,4; add.u64 %rd4,%rd1,%rd4; ld.global.f32 %f5,[%rd4];
                sub.f32 %f5,%f5,%f1; mul.f32 %f5,%f5,0f3FB8AA3B; ex2.approx.f32 %f5,%f5; div.rn.f32 %f5,%f5,%f3; setp.eq.u32 %p,%r8,%r9; @%p sub.f32 %f5,%f5,0f3F800000; div.rn.f32 %f5,%f5,%f4; st.global.f32 [%rd6],%f5;
            CEB_DONE: ret;
            }

            .visible .entry adam_step(
                .param .u32 n,.param .f32 lr,.param .f32 beta1,.param .f32 beta2,.param .f32 eps,.param .f32 corr1,.param .f32 corr2,
                .param .u64 parameter,.param .u64 gradient,.param .u64 first,.param .u64 second)
            {
                .reg .pred %p;
                .reg .b32 %r<6>;
                .reg .b64 %rd<12>;
                .reg .f32 %f<16>;

                ld.param.u32 %r1,[n];
                ld.param.f32 %f1,[lr];
                ld.param.f32 %f2,[beta1];
                ld.param.f32 %f3,[beta2];
                ld.param.f32 %f4,[eps];
                ld.param.f32 %f5,[corr1];
                ld.param.f32 %f6,[corr2];
                ld.param.u64 %rd1,[parameter];
                ld.param.u64 %rd2,[gradient];
                ld.param.u64 %rd3,[first];
                ld.param.u64 %rd4,[second];

                mov.u32 %r2,%ctaid.x;
                mov.u32 %r3,%ntid.x;
                mov.u32 %r4,%tid.x;
                mad.lo.u32 %r2,%r2,%r3,%r4;
                setp.ge.u32 %p,%r2,%r1;
                @%p bra ADAM_DONE;

                mul.wide.u32 %rd5,%r2,4;
                add.u64 %rd6,%rd1,%rd5;
                add.u64 %rd7,%rd2,%rd5;
                add.u64 %rd8,%rd3,%rd5;
                add.u64 %rd9,%rd4,%rd5;

                ld.global.f32 %f7,[%rd6];
                ld.global.f32 %f8,[%rd7];
                ld.global.f32 %f9,[%rd8];
                ld.global.f32 %f10,[%rd9];

                sub.f32 %f11,0f3F800000,%f2;
                mul.f32 %f12,%f11,%f8;
                mul.f32 %f13,%f2,%f9;
                add.f32 %f13,%f13,%f12;

                mul.f32 %f14,%f8,%f8;
                sub.f32 %f11,0f3F800000,%f3;
                mul.f32 %f12,%f11,%f14;
                mul.f32 %f15,%f3,%f10;
                add.f32 %f15,%f15,%f12;

                st.global.f32 [%rd8],%f13;
                st.global.f32 [%rd9],%f15;

                div.rn.f32 %f13,%f13,%f5;
                div.rn.f32 %f15,%f15,%f6;
                sqrt.rn.f32 %f15,%f15;
                add.f32 %f15,%f15,%f4;
                div.rn.f32 %f13,%f13,%f15;
                mul.f32 %f13,%f13,%f1;
                sub.f32 %f7,%f7,%f13;
                st.global.f32 [%rd6],%f7;

            ADAM_DONE:
                ret;
            }
            .visible .entry zero(
                .param .u32 n,.param .u64 data)
            {
                .reg .pred %p; .reg .b32 %r<5>; .reg .b64 %rd<3>;
                ld.param.u32 %r1,[n]; ld.param.u64 %rd1,[data];
                mov.u32 %r2,%ctaid.x; mov.u32 %r3,%ntid.x; mov.u32 %r4,%tid.x; mad.lo.u32 %r2,%r2,%r3,%r4;
                setp.ge.u32 %p,%r2,%r1; @%p bra ZERO_DONE;
                mul.wide.u32 %rd2,%r2,4; add.u64 %rd2,%rd1,%rd2; st.global.f32 [%rd2],0f00000000;
            ZERO_DONE: ret;
            }

            .visible .entry embedding_gather(
                .param .u32 tokens,.param .u32 dim,.param .u64 ids,.param .u64 weights,.param .u64 output)
            {
                .reg .pred %p; .reg .b32 %r<8>; .reg .b64 %rd<8>; .reg .f32 %f1;
                ld.param.u32 %r1,[tokens]; ld.param.u32 %r2,[dim]; ld.param.u64 %rd1,[ids]; ld.param.u64 %rd2,[weights]; ld.param.u64 %rd3,[output];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                mul.lo.u32 %r6,%r1,%r2; setp.ge.u32 %p,%r3,%r6; @%p bra EG_DONE;
                div.u32 %r7,%r3,%r2; rem.u32 %r6,%r3,%r2;
                mul.wide.u32 %rd4,%r7,4; add.u64 %rd4,%rd1,%rd4; ld.global.u32 %r7,[%rd4];
                mul.lo.u32 %r7,%r7,%r2; add.u32 %r7,%r7,%r6; mul.wide.u32 %rd5,%r7,4; add.u64 %rd5,%rd2,%rd5;
                mul.wide.u32 %rd6,%r3,4; add.u64 %rd6,%rd3,%rd6; ld.global.f32 %f1,[%rd5]; st.global.f32 [%rd6],%f1;
            EG_DONE: ret;
            }
            .visible .entry embedding_scatter_add(
                .param .u32 tokens,.param .u32 dim,.param .u32 vocab,.param .u64 ids,.param .u64 gradient,.param .u64 output)
            {
                .reg .pred %p<3>; .reg .b32 %r<10>; .reg .b64 %rd<8>; .reg .f32 %f<2>;
                ld.param.u32 %r1,[tokens]; ld.param.u32 %r2,[dim]; ld.param.u32 %r3,[vocab]; ld.param.u64 %rd1,[ids]; ld.param.u64 %rd2,[gradient]; ld.param.u64 %rd3,[output];
                mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.u32 %r4,%r4,%r5,%r6;
                mul.lo.u32 %r7,%r3,%r2; setp.ge.u32 %p1,%r4,%r7; @%p1 bra ES_DONE;
                div.u32 %r8,%r4,%r2; rem.u32 %r9,%r4,%r2;
                mov.f32 %f1,0f00000000; mov.u32 %r6,0;
            ES_LOOP: setp.ge.u32 %p2,%r6,%r1; @%p2 bra ES_STORE;
                mul.wide.u32 %rd4,%r6,4; add.u64 %rd4,%rd1,%rd4; ld.global.u32 %r5,[%rd4]; setp.eq.u32 %p2,%r5,%r8; @!%p2 bra ES_NEXT;
                mul.lo.u32 %r5,%r6,%r2; add.u32 %r5,%r5,%r9; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd2,%rd5; ld.global.f32 %f0,[%rd5]; add.f32 %f1,%f1,%f0;
            ES_NEXT: add.u32 %r6,%r6,1; bra ES_LOOP;
            ES_STORE: mul.lo.u32 %r5,%r8,%r2; add.u32 %r5,%r5,%r9; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd3,%rd5; st.global.f32 [%rd5],%f1;
            ES_DONE: ret;
            }
            .visible .entry copy_head(
                .param .u32 rows,.param .u32 headCols,.param .u32 outputCols,.param .u32 offset,
                .param .u64 src,.param .u64 dst)
            {
                .reg .pred %p; .reg .b32 %r<10>; .reg .b64 %rd<6>; .reg .f32 %f1;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[headCols]; ld.param.u32 %r3,[outputCols]; ld.param.u32 %r4,[offset];
                ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst];
                mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x; mad.lo.u32 %r5,%r5,%r6,%r7;
                mul.lo.u32 %r8,%r1,%r2; setp.ge.u32 %p,%r5,%r8; @%p bra CH_DONE;
                div.u32 %r6,%r5,%r2; rem.u32 %r7,%r5,%r2;
                mul.lo.u32 %r9,%r6,%r2; add.u32 %r9,%r9,%r7; mul.wide.u32 %rd3,%r9,4; add.u64 %rd3,%rd1,%rd3;
                mul.lo.u32 %r9,%r6,%r3; add.u32 %r9,%r9,%r4; add.u32 %r9,%r9,%r7; mul.wide.u32 %rd4,%r9,4; add.u64 %rd4,%rd2,%rd4;
                ld.global.f32 %f1,[%rd3]; st.global.f32 [%rd4],%f1;
            CH_DONE: ret;
            }

            .visible .entry extract_head(
                .param .u32 rows,.param .u32 headCols,.param .u32 outputCols,.param .u32 offset,
                .param .u64 src,.param .u64 dst)
            {
                .reg .pred %p; .reg .b32 %r<10>; .reg .b64 %rd<6>; .reg .f32 %f1;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[headCols]; ld.param.u32 %r3,[outputCols]; ld.param.u32 %r4,[offset];
                ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst];
                mov.u32 %r5,%ctaid.x; mov.u32 %r6,%ntid.x; mov.u32 %r7,%tid.x; mad.lo.u32 %r5,%r5,%r6,%r7;
                mul.lo.u32 %r8,%r1,%r2; setp.ge.u32 %p,%r5,%r8; @%p bra EH_DONE;
                div.u32 %r6,%r5,%r2; rem.u32 %r7,%r5,%r2;
                mul.lo.u32 %r9,%r6,%r3; add.u32 %r9,%r9,%r4; add.u32 %r9,%r9,%r7; mul.wide.u32 %rd3,%r9,4; add.u64 %rd3,%rd1,%rd3;
                mul.lo.u32 %r9,%r6,%r2; add.u32 %r9,%r9,%r7; mul.wide.u32 %rd4,%r9,4; add.u64 %rd4,%rd2,%rd4;
                ld.global.f32 %f1,[%rd3]; st.global.f32 [%rd4],%f1;
            EH_DONE: ret;
            }

            .visible .entry copy_rows(
                .param .u32 rows,.param .u32 cols,.param .u64 src,.param .u64 dst)
            {
                .reg .pred %p; .reg .b32 %r<7>; .reg .b64 %rd<5>; .reg .f32 %f1;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                mul.lo.u32 %r6,%r1,%r2; setp.ge.u32 %p,%r3,%r6; @%p bra CR_DONE;
                mul.wide.u32 %rd3,%r3,4; add.u64 %rd4,%rd1,%rd3; add.u64 %rd3,%rd2,%rd3; ld.global.f32 %f1,[%rd4]; st.global.f32 [%rd3],%f1;
            CR_DONE: ret;
            }
            .visible .entry copy_row(
                .param .u32 cols,.param .u32 source_row,.param .u32 destination_row,
                .param .u64 src,.param .u64 dst)
            {
                .reg .pred %p; .reg .b32 %r<7>; .reg .b64 %rd<6>; .reg .f32 %f1;
                ld.param.u32 %r1,[cols]; ld.param.u32 %r2,[source_row]; ld.param.u32 %r3,[destination_row];
                ld.param.u64 %rd1,[src]; ld.param.u64 %rd2,[dst];
                mov.u32 %r4,%ctaid.x; mov.u32 %r5,%ntid.x; mov.u32 %r6,%tid.x; mad.lo.u32 %r4,%r4,%r5,%r6;
                setp.ge.u32 %p,%r4,%r1; @%p bra COPY_ROW_DONE;

                mul.lo.u32 %r5,%r2,%r1; add.u32 %r5,%r5,%r4; mul.wide.u32 %rd3,%r5,4; add.u64 %rd3,%rd1,%rd3;
                mul.lo.u32 %r5,%r3,%r1; add.u32 %r5,%r5,%r4; mul.wide.u32 %rd4,%r5,4; add.u64 %rd4,%rd2,%rd4;
                ld.global.f32 %f1,[%rd3]; st.global.f32 [%rd4],%f1;
            COPY_ROW_DONE: ret;
            }

            .visible .entry layernorm_forward(
                .param .u32 rows,.param .u32 cols,.param .f32 eps,
                .param .u64 input,.param .u64 gamma,.param .u64 beta,.param .u64 output)
            {
                .reg .pred %p; .reg .b32 %r<9>; .reg .b64 %rd<8>; .reg .f32 %f<9>;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.f32 %f1,[eps];
                ld.param.u64 %rd1,[input]; ld.param.u64 %rd2,[gamma]; ld.param.u64 %rd3,[beta]; ld.param.u64 %rd4,[output];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                mul.lo.u32 %r6,%r1,%r2; setp.ge.u32 %p,%r3,%r6; @%p bra LNF_DONE;
                div.u32 %r7,%r3,%r2; rem.u32 %r8,%r3,%r2;
                mov.f32 %f2,0f00000000; mov.u32 %r5,0;
            LNF_M: setp.ge.u32 %p,%r5,%r2; @%p bra LNF_MD;
                mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r5; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd1,%rd5;
                ld.global.f32 %f3,[%rd5]; add.f32 %f2,%f2,%f3; add.u32 %r5,%r5,1; bra LNF_M;
            LNF_MD: cvt.rn.f32.u32 %f4,%r2; div.rn.f32 %f2,%f2,%f4; mov.f32 %f5,0f00000000; mov.u32 %r5,0;
            LNF_V: setp.ge.u32 %p,%r5,%r2; @%p bra LNF_VD;
                mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r5; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd1,%rd5;
                ld.global.f32 %f3,[%rd5]; sub.f32 %f3,%f3,%f2; mul.f32 %f3,%f3,%f3; add.f32 %f5,%f5,%f3;
                add.u32 %r5,%r5,1; bra LNF_V;
            LNF_VD: div.rn.f32 %f5,%f5,%f4; add.f32 %f5,%f5,%f1; sqrt.rn.f32 %f5,%f5;
                mul.wide.u32 %rd5,%r3,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f3,[%rd5]; sub.f32 %f3,%f3,%f2; div.rn.f32 %f3,%f3,%f5;
                mul.wide.u32 %rd6,%r8,4; add.u64 %rd6,%rd2,%rd6; ld.global.f32 %f6,[%rd6]; mul.f32 %f3,%f3,%f6;
                mul.wide.u32 %rd7,%r8,4; add.u64 %rd7,%rd3,%rd7; ld.global.f32 %f7,[%rd7]; add.f32 %f3,%f3,%f7;
                mul.wide.u32 %rd6,%r3,4; add.u64 %rd6,%rd4,%rd6; st.global.f32 [%rd6],%f3;
            LNF_DONE: ret;
            }

            .visible .entry layernorm_backward(
                .param .u32 rows,.param .u32 cols,.param .f32 eps,
                .param .u64 input,.param .u64 gradient,.param .u64 gamma,.param .u64 output)
            {
                .reg .pred %p; .reg .b32 %r<9>; .reg .b64 %rd<8>; .reg .f32 %f<13>;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.f32 %f1,[eps];
                ld.param.u64 %rd1,[input]; ld.param.u64 %rd2,[gradient]; ld.param.u64 %rd3,[gamma]; ld.param.u64 %rd4,[output];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                mul.lo.u32 %r6,%r1,%r2; setp.ge.u32 %p,%r3,%r6; @%p bra LNB_DONE;
                div.u32 %r7,%r3,%r2; rem.u32 %r8,%r3,%r2;
                mov.f32 %f2,0f00000000; mov.u32 %r5,0;
            LNB_M: setp.ge.u32 %p,%r5,%r2; @%p bra LNB_MD;
                mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r5; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd1,%rd5;
                ld.global.f32 %f3,[%rd5]; add.f32 %f2,%f2,%f3; add.u32 %r5,%r5,1; bra LNB_M;
            LNB_MD: cvt.rn.f32.u32 %f4,%r2; div.rn.f32 %f2,%f2,%f4; mov.f32 %f5,0f00000000; mov.u32 %r5,0;
            LNB_V: setp.ge.u32 %p,%r5,%r2; @%p bra LNB_VD;
                mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r5; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd1,%rd5;
                ld.global.f32 %f3,[%rd5]; sub.f32 %f3,%f3,%f2; mul.f32 %f3,%f3,%f3; add.f32 %f5,%f5,%f3;
                add.u32 %r5,%r5,1; bra LNB_V;
            LNB_VD: div.rn.f32 %f5,%f5,%f4; add.f32 %f5,%f5,%f1; sqrt.rn.f32 %f5,%f5; div.rn.f32 %f5,0f3F800000,%f5;
                mov.f32 %f6,0f00000000; mov.f32 %f7,0f00000000; mov.u32 %r5,0;
            LNB_S: setp.ge.u32 %p,%r5,%r2; @%p bra LNB_SD;
                mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r5; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd2,%rd5; ld.global.f32 %f3,[%rd5];
                mul.wide.u32 %rd6,%r5,4; add.u64 %rd6,%rd3,%rd6; ld.global.f32 %f8,[%rd6]; mul.f32 %f9,%f3,%f8; add.f32 %f6,%f6,%f9;
                mul.lo.u32 %r6,%r7,%r2; add.u32 %r6,%r6,%r5; mul.wide.u32 %rd5,%r6,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f10,[%rd5]; sub.f32 %f10,%f10,%f2; mul.f32 %f10,%f10,%f5;
                mul.f32 %f9,%f3,%f8; mul.f32 %f9,%f9,%f10; add.f32 %f7,%f7,%f9; add.u32 %r5,%r5,1; bra LNB_S;
            LNB_SD: div.rn.f32 %f6,%f6,%f4; div.rn.f32 %f7,%f7,%f4;
                mul.f32 %f12,%f5,%f5; mul.f32 %f12,%f12,%f1; sub.f32 %f12,0f3F800000,%f12;
                mul.wide.u32 %rd5,%r3,4; add.u64 %rd5,%rd2,%rd5; ld.global.f32 %f3,[%rd5];
                mul.wide.u32 %rd6,%r8,4; add.u64 %rd6,%rd3,%rd6; ld.global.f32 %f8,[%rd6]; mul.f32 %f9,%f3,%f8;
                mul.wide.u32 %rd5,%r3,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f10,[%rd5]; sub.f32 %f10,%f10,%f2;
                mul.f32 %f11,%f10,%f5; mul.f32 %f11,%f11,%f7; mul.f32 %f11,%f11,%f12; sub.f32 %f9,%f9,%f6; sub.f32 %f9,%f9,%f11; mul.f32 %f9,%f9,%f5;
                mul.wide.u32 %rd6,%r3,4; add.u64 %rd6,%rd4,%rd6; st.global.f32 [%rd6],%f9;
            LNB_DONE: ret;
            }

            .visible .entry layernorm_param_grad(
                .param .u32 rows,.param .u32 cols,
                .param .u64 input,.param .u64 gradient,.param .u64 gammaGradient,.param .u64 betaGradient)
            {
                .reg .pred %p; .reg .b32 %r<8>; .reg .b64 %rd<8>; .reg .f32 %f<9>;
                ld.param.u32 %r1,[rows]; ld.param.u32 %r2,[cols]; ld.param.u64 %rd1,[input]; ld.param.u64 %rd2,[gradient];
                ld.param.u64 %rd3,[gammaGradient]; ld.param.u64 %rd4,[betaGradient];
                mov.u32 %r3,%ctaid.x; mov.u32 %r4,%ntid.x; mov.u32 %r5,%tid.x; mad.lo.u32 %r3,%r3,%r4,%r5;
                setp.ge.u32 %p,%r3,%r2; @%p bra LNG_DONE;
                mov.f32 %f1,0f00000000; mov.f32 %f2,0f00000000; mov.u32 %r6,0;
            LNG_ROW: setp.ge.u32 %p,%r6,%r1; @%p bra LNG_STORE;
                mov.f32 %f3,0f00000000; mov.u32 %r7,0;
            LNG_M: setp.ge.u32 %p,%r7,%r2; @%p bra LNG_MD;
                mul.lo.u32 %r5,%r6,%r2; add.u32 %r5,%r5,%r7; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f4,[%rd5];
                add.f32 %f3,%f3,%f4; add.u32 %r7,%r7,1; bra LNG_M;
            LNG_MD: cvt.rn.f32.u32 %f5,%r2; div.rn.f32 %f3,%f3,%f5; mov.f32 %f4,0f00000000; mov.u32 %r7,0;
            LNG_V: setp.ge.u32 %p,%r7,%r2; @%p bra LNG_VD;
                mul.lo.u32 %r5,%r6,%r2; add.u32 %r5,%r5,%r7; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f6,[%rd5];
                sub.f32 %f6,%f6,%f3; mul.f32 %f6,%f6,%f6; add.f32 %f4,%f4,%f6; add.u32 %r7,%r7,1; bra LNG_V;
            LNG_VD: div.rn.f32 %f4,%f4,%f5; add.f32 %f4,%f4,0f3727C5AC; sqrt.rn.f32 %f4,%f4;
                mul.lo.u32 %r5,%r6,%r2; add.u32 %r5,%r5,%r3; mul.wide.u32 %rd5,%r5,4; add.u64 %rd5,%rd1,%rd5; ld.global.f32 %f6,[%rd5];
                mul.wide.u32 %rd6,%r5,4; add.u64 %rd6,%rd2,%rd6; ld.global.f32 %f7,[%rd6];
                sub.f32 %f6,%f6,%f3; div.rn.f32 %f6,%f6,%f4; mul.f32 %f8,%f7,%f6;
                add.f32 %f1,%f1,%f8; add.f32 %f2,%f2,%f7; add.u32 %r6,%r6,1; bra LNG_ROW;
            LNG_STORE: mul.wide.u32 %rd5,%r3,4; add.u64 %rd5,%rd3,%rd5; st.global.f32 [%rd5],%f1; mul.wide.u32 %rd5,%r3,4; add.u64 %rd5,%rd4,%rd5; st.global.f32 [%rd5],%f2;
            LNG_DONE: ret;
            }
            """;

    private static CUmodule module;
    private static CUfunction argmaxFunction, transposeFunction, softmaxFunction, softmaxBackwardFunction, addBiasFunction, sumColumnsFunction, copyHeadFunction, extractHeadFunction;
    private static CUfunction scaleFunction, binaryFunction, unaryFunction, geluForwardFunction, geluBackwardFunction;
    private static CUfunction zeroFunction, embeddingGatherFunction, embeddingScatterAddFunction, copyRowsFunction, copyRowFunction;
    private static CUfunction layerNormForwardFunction, layerNormBackwardFunction, layerNormParamGradFunction;
    private static CUfunction crossEntropyForwardFunction, crossEntropyBackwardFunction;
    private static CUfunction sumRowsFunction;
    private static CUfunction adamStepFunction;

    private CudaKernels() {}

    static synchronized void argmaxToDevice(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded();
        launch(argmaxFunction, rows,
                Pointer.to(new int[]{rows}),
                Pointer.to(new int[]{columns}),
                Pointer.to(input),
                Pointer.to(output));
    }

    static synchronized int argmax(CUdeviceptr input, int rows, int columns) {
        CudaIntBuffer result = new CudaIntBuffer(rows);
        try {
            argmaxToDevice(input, result.pointer(), rows, columns);
            return result.toArray()[0];
        } finally {
            result.close();
        }
    }

    static synchronized void transpose(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(transposeFunction, rows*columns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void softmax(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(softmaxFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void softmaxInPlace(CUdeviceptr data, int rows, int columns) {
        ensureLoaded(); launch(softmaxFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(data), Pointer.to(data));
    }
    static synchronized void softmaxBackward(CUdeviceptr softmaxOutput, CUdeviceptr gradient, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(softmaxBackwardFunction, rows, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(softmaxOutput), Pointer.to(gradient), Pointer.to(output));
    }
    static synchronized void addBias(CUdeviceptr data, CUdeviceptr bias, int rows, int columns) {
        ensureLoaded(); launch(addBiasFunction, rows*columns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(data), Pointer.to(bias));
    }
    static synchronized void sumRows(CUdeviceptr input,CUdeviceptr output,int rows,int columns){ensureLoaded();launch(sumRowsFunction,rows,Pointer.to(new int[]{rows}),Pointer.to(new int[]{columns}),Pointer.to(input),Pointer.to(output));}
    static synchronized void copyHead(CUdeviceptr src, CUdeviceptr dst, int rows, int headColumns, int outputColumns, int offset) { ensureLoaded(); launch(copyHeadFunction, rows * headColumns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{headColumns}), Pointer.to(new int[]{outputColumns}), Pointer.to(new int[]{offset}), Pointer.to(src), Pointer.to(dst)); }
    static synchronized void extractHead(CUdeviceptr src, CUdeviceptr dst, int rows, int headColumns, int outputColumns, int offset) { ensureLoaded(); launch(extractHeadFunction, rows * headColumns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{headColumns}), Pointer.to(new int[]{outputColumns}), Pointer.to(new int[]{offset}), Pointer.to(src), Pointer.to(dst)); }
    static synchronized void sumColumns(CUdeviceptr input, CUdeviceptr output, int rows, int columns) {
        ensureLoaded(); launch(sumColumnsFunction, columns, Pointer.to(new int[]{rows}), Pointer.to(new int[]{columns}), Pointer.to(input), Pointer.to(output));
    }
    static synchronized void scale(CUdeviceptr data, int size, float scalar) {
        ensureLoaded(); launch(scaleFunction,size,Pointer.to(new int[]{size}),Pointer.to(new float[]{scalar}),Pointer.to(data));
    }
    static synchronized void add(CUdeviceptr a, CUdeviceptr b, int n){binary(a,b,n,0);}
    static synchronized void subtract(CUdeviceptr a, CUdeviceptr b, int n){binary(a,b,n,1);}
    static synchronized void multiply(CUdeviceptr a, CUdeviceptr b, int n){binary(a,b,n,2);}
    static synchronized void sqrt(CUdeviceptr d,int n){unary(d,n,0);}
    static synchronized void exp(CUdeviceptr d,int n){unary(d,n,1);}
    static synchronized void log(CUdeviceptr d,int n){unary(d,n,2);}
    static synchronized void geluForward(CUdeviceptr i,CUdeviceptr o,int n){ensureLoaded();launch(geluForwardFunction,n,Pointer.to(new int[]{n}),Pointer.to(i),Pointer.to(o));}
    static synchronized void geluBackward(CUdeviceptr i,CUdeviceptr g,CUdeviceptr o,int n){ensureLoaded();launch(geluBackwardFunction,n,Pointer.to(new int[]{n}),Pointer.to(i),Pointer.to(g),Pointer.to(o));}
    static synchronized void adamStep(CUdeviceptr parameter,CUdeviceptr gradient,CUdeviceptr first,CUdeviceptr second,int n,float lr,float beta1,float beta2,float eps,float corr1,float corr2){
        ensureLoaded(); launch(adamStepFunction,n,Pointer.to(new int[]{n}),Pointer.to(new float[]{lr}),Pointer.to(new float[]{beta1}),Pointer.to(new float[]{beta2}),Pointer.to(new float[]{eps}),Pointer.to(new float[]{corr1}),Pointer.to(new float[]{corr2}),Pointer.to(parameter),Pointer.to(gradient),Pointer.to(first),Pointer.to(second));
    }
    static synchronized void crossEntropyForward(CUdeviceptr logits, CUdeviceptr targets, CUdeviceptr losses, int rows, int cols) {
        ensureLoaded(); launch(crossEntropyForwardFunction,rows,Pointer.to(new int[]{rows}),Pointer.to(new int[]{cols}),Pointer.to(logits),Pointer.to(targets),Pointer.to(losses));
    }
    static synchronized void crossEntropyBackward(CUdeviceptr logits, CUdeviceptr targets, CUdeviceptr gradient, int rows, int cols) {
        ensureLoaded(); launch(crossEntropyBackwardFunction,rows*cols,Pointer.to(new int[]{rows}),Pointer.to(new int[]{cols}),Pointer.to(logits),Pointer.to(targets),Pointer.to(gradient));
    }
    static synchronized void zero(CUdeviceptr d,int n){ensureLoaded();launch(zeroFunction,n,Pointer.to(new int[]{n}),Pointer.to(d));}
    static synchronized void copyRows(CUdeviceptr s,CUdeviceptr d,int rows,int cols){ensureLoaded();launch(copyRowsFunction,rows*cols,Pointer.to(new int[]{rows}),Pointer.to(new int[]{cols}),Pointer.to(s),Pointer.to(d));}
    static synchronized void copyRow(CUdeviceptr s,CUdeviceptr d,int cols,int sourceRow,int destinationRow){ensureLoaded();launch(copyRowFunction,cols,Pointer.to(new int[]{cols}),Pointer.to(new int[]{sourceRow}),Pointer.to(new int[]{destinationRow}),Pointer.to(s),Pointer.to(d));}
    static synchronized void embeddingGather(CUdeviceptr ids,CUdeviceptr w,CUdeviceptr o,int t,int dim){ensureLoaded();launch(embeddingGatherFunction,t*dim,Pointer.to(new int[]{t}),Pointer.to(new int[]{dim}),Pointer.to(ids),Pointer.to(w),Pointer.to(o));}
    static synchronized void embeddingScatterAdd(CUdeviceptr ids,CUdeviceptr g,CUdeviceptr o,int t,int dim,int vocab){ensureLoaded();launch(embeddingScatterAddFunction,vocab*dim,Pointer.to(new int[]{t}),Pointer.to(new int[]{dim}),Pointer.to(new int[]{vocab}),Pointer.to(ids),Pointer.to(g),Pointer.to(o));}
    static synchronized void layerNormForward(CUdeviceptr i,CUdeviceptr g,CUdeviceptr b,CUdeviceptr o,int r,int c,float e){ensureLoaded();launch(layerNormForwardFunction,r*c,Pointer.to(new int[]{r}),Pointer.to(new int[]{c}),Pointer.to(new float[]{e}),Pointer.to(i),Pointer.to(g),Pointer.to(b),Pointer.to(o));}
    static synchronized void layerNormBackward(CUdeviceptr i,CUdeviceptr g,CUdeviceptr gamma,CUdeviceptr o,int r,int c,float e){ensureLoaded();launch(layerNormBackwardFunction,r*c,Pointer.to(new int[]{r}),Pointer.to(new int[]{c}),Pointer.to(new float[]{e}),Pointer.to(i),Pointer.to(g),Pointer.to(gamma),Pointer.to(o));}
    static synchronized void layerNormParamGrad(CUdeviceptr i,CUdeviceptr g,CUdeviceptr gg,CUdeviceptr bg,int r,int c){ensureLoaded();launch(layerNormParamGradFunction,c,Pointer.to(new int[]{r}),Pointer.to(new int[]{c}),Pointer.to(i),Pointer.to(g),Pointer.to(gg),Pointer.to(bg));}

    private static void binary(CUdeviceptr a,CUdeviceptr b,int n,int op){ensureLoaded();launch(binaryFunction,n,Pointer.to(new int[]{n}),Pointer.to(a),Pointer.to(b),Pointer.to(new int[]{op}));}
    private static void unary(CUdeviceptr d,int n,int op){ensureLoaded();launch(unaryFunction,n,Pointer.to(new int[]{n}),Pointer.to(d),Pointer.to(new int[]{op}));}
    private static void launch(CUfunction f,int n,Pointer... p){
        CudaContext.get(); int bs=256, gs=(n+bs-1)/bs;
        JCudaDriver.cuLaunchKernel(f,gs,1,1,bs,1,1,0,null,Pointer.to(p),null); JCudaDriver.cuCtxSynchronize();
    }
    private static void ensureLoaded(){
        if(module!=null && argmaxFunction!=null && transposeFunction!=null && softmaxFunction!=null && softmaxBackwardFunction!=null && addBiasFunction!=null && sumColumnsFunction!=null && sumRowsFunction!=null && copyHeadFunction!=null && extractHeadFunction!=null && scaleFunction!=null && binaryFunction!=null && unaryFunction!=null && geluForwardFunction!=null && geluBackwardFunction!=null && zeroFunction!=null && embeddingGatherFunction!=null && embeddingScatterAddFunction!=null && copyRowsFunction!=null && copyRowFunction!=null && layerNormForwardFunction!=null && layerNormBackwardFunction!=null && layerNormParamGradFunction!=null && crossEntropyForwardFunction!=null && crossEntropyBackwardFunction!=null && adamStepFunction!=null)return;
        CudaContext.get(); module=new CUmodule(); JCudaDriver.cuModuleLoadData(module,KERNELS_PTX);
        argmaxFunction=getFunction("argmax_rows"); transposeFunction=getFunction("transpose"); softmaxFunction=getFunction("softmax_rows"); softmaxBackwardFunction=getFunction("softmax_backward"); addBiasFunction=getFunction("add_bias"); sumColumnsFunction=getFunction("sum_columns"); sumRowsFunction=getFunction("sum_rows"); copyHeadFunction=getFunction("copy_head"); extractHeadFunction=getFunction("extract_head");
        scaleFunction=getFunction("scale"); binaryFunction=getFunction("binary_op"); unaryFunction=getFunction("unary_op");
        geluForwardFunction=getFunction("gelu_forward"); geluBackwardFunction=getFunction("gelu_backward"); zeroFunction=getFunction("zero");
        embeddingGatherFunction=getFunction("embedding_gather"); embeddingScatterAddFunction=getFunction("embedding_scatter_add"); copyRowsFunction=getFunction("copy_rows"); copyRowFunction=getFunction("copy_row");
        layerNormForwardFunction=getFunction("layernorm_forward"); layerNormBackwardFunction=getFunction("layernorm_backward"); layerNormParamGradFunction=getFunction("layernorm_param_grad");
        crossEntropyForwardFunction=getFunction("cross_entropy_forward"); crossEntropyBackwardFunction=getFunction("cross_entropy_backward"); adamStepFunction=getFunction("adam_step");
    }
    private static CUfunction getFunction(String name){CUfunction f=new CUfunction();JCudaDriver.cuModuleGetFunction(f,module,name);return f;}
}