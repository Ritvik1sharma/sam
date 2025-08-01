from sam.sim.src.rd_scanner import CompressedCrdRdScan
from sam.sim.src.wr_scanner import ValsWrScan
from sam.sim.src.joiner import Intersect2, Union2
from sam.sim.src.compute import Multiply2, Add2
from sam.sim.src.crd_manager import CrdDrop, CrdHold
from sam.sim.src.repeater import Repeat, RepeatSigGen
from sam.sim.src.accumulator import Reduce
from sam.sim.src.accumulator import SparseAccumulator1,SpAcc1New
from sam.sim.src.token import *
from sam.sim.test.test import *
from sam.sim.test.gold import *

def test_matmul_ikj2(B_data, C_data, debug=False, backpressure=False, depth=10000, fill=0):
    B_shape, B_crds, B_segs, B_vals = B_data
    C_shape, C_crds, C_segs, C_vals = C_data
    
    B_crd0, B_crd1 = B_crds
    C_crd0, C_crd1 = C_crds
    B_seg0, B_seg1 = B_segs
    C_seg0, C_seg1 = C_segs
    B_vals = [1]*len(B_vals)
    C_vals = [1]*len(C_vals)
        
    fiberlookup_Bi_19 = CompressedCrdRdScan(name="Bi", crd_arr=B_crd0, seg_arr=B_seg0, back_en=backpressure, depth=depth)
    fiberlookup_Bk_14 = CompressedCrdRdScan(name="Bk", crd_arr=B_crd1, seg_arr=B_seg1, back_en=backpressure, depth=depth)
    repsiggen_i_17 = RepeatSigGen(back_en=backpressure, depth=depth)
    repeat_Ci_16 = Repeat(back_en=backpressure, depth=depth)
    fiberlookup_Ck_15 = CompressedCrdRdScan(name="Ck", crd_arr=C_crd0, seg_arr=C_seg0, back_en=backpressure, depth=depth)
    intersectk_13 = Intersect2(back_en=backpressure, depth=depth)
    fiberlookup_Cj_12 = CompressedCrdRdScan(name="Cj", crd_arr=C_crd1, seg_arr=C_seg1, back_en=backpressure, depth=depth)
    arrayvals_C_8 = Array(name="C", init_arr=C_vals, back_en=backpressure, depth=depth)
    repsiggen_j_10 = RepeatSigGen(back_en=backpressure, depth=depth)
    repeat_Bj_9 = Repeat(back_en=backpressure, depth=depth)
    arrayvals_B_7 = Array(name="B", init_arr=B_vals, back_en=backpressure, depth=depth)
    mul_6 = Multiply2(back_en=backpressure, depth=depth)
    # spaccumulator1_3 = SpAcc1New(valtype=float, val_stkn=True)
    crdhold_5 = CrdHold(back_en=backpressure, depth=depth)
    crdhold_4 = CrdHold(back_en=backpressure, depth=depth)    
    spaccumulator1_3 = SparseAccumulator1(back_en=backpressure, depth=depth)
    spaccumulator1_3_drop_crd_inner = StknDrop(back_en=backpressure, depth=depth)
    spaccumulator1_3_drop_crd_outer = StknDrop(back_en=backpressure, depth=depth)
    spaccumulator1_3_drop_val = StknDrop(back_en=backpressure, depth=depth)
    fiberwrite_Xvals_0 = ValsWrScan(name="vals", size=1 * B_shape[0] * C_shape[1], fill=fill, back_en=backpressure, depth=depth)
    fiberwrite_X1_1 = CompressWrScan(name="X1", seg_size=B_shape[0]+1, size=B_shape[0]*C_shape[1], fill=fill, back_en=backpressure, depth=depth)
    fiberwrite_X0_2 = CompressWrScan(name="X0", seg_size=2, size=B_shape[0], fill=fill, back_en=backpressure, depth=depth)
    in_ref_B = [0, 'D']
    in_ref_C = [0, 'D']
    done = False
    time_cnt = 0
    while not done and time_cnt < TIMEOUT:
        if len(in_ref_B) > 0:
            fiberlookup_Bi_19.set_in_ref(in_ref_B.pop(0), "")
        fiberlookup_Bk_14.set_in_ref(fiberlookup_Bi_19.out_ref(), fiberlookup_Bi_19)
        repsiggen_i_17.set_istream(fiberlookup_Bi_19.out_crd(), fiberlookup_Bi_19)
        if len(in_ref_C) > 0:
            repeat_Ci_16.set_in_ref(in_ref_C.pop(0), "")
        repeat_Ci_16.set_in_repsig(repsiggen_i_17.out_repsig(), repsiggen_i_17)
        fiberlookup_Ck_15.set_in_ref(repeat_Ci_16.out_ref(), repeat_Ci_16)
        intersectk_13.set_in1(fiberlookup_Ck_15.out_ref(), fiberlookup_Ck_15.out_crd(), fiberlookup_Ck_15)
        intersectk_13.set_in2(fiberlookup_Bk_14.out_ref(), fiberlookup_Bk_14.out_crd(), fiberlookup_Bk_14)
        
        crdhold_5.set_outer_crd(fiberlookup_Bi_19.out_crd(), fiberlookup_Bi_19)
        crdhold_5.set_inner_crd(intersectk_13.out_crd(), intersectk_13)
        
        fiberlookup_Cj_12.set_in_ref(intersectk_13.out_ref1(), intersectk_13)
        arrayvals_C_8.set_load(fiberlookup_Cj_12.out_ref(), fiberlookup_Cj_12)
        
        crdhold_4.set_outer_crd(crdhold_5.out_crd_outer(), crdhold_5)
        crdhold_4.set_inner_crd(fiberlookup_Cj_12.out_crd(), fiberlookup_Cj_12)
        
        repsiggen_j_10.set_istream(fiberlookup_Cj_12.out_crd(), fiberlookup_Cj_12)
        repeat_Bj_9.set_in_ref(intersectk_13.out_ref2(), intersectk_13)
        repeat_Bj_9.set_in_repsig(repsiggen_j_10.out_repsig(), repsiggen_j_10)
        arrayvals_B_7.set_load(repeat_Bj_9.out_ref(), repeat_Bj_9)
        mul_6.set_in1(arrayvals_B_7.out_val(), arrayvals_B_7)
        mul_6.set_in2(arrayvals_C_8.out_val(), arrayvals_C_8)
        
        spaccumulator1_3_drop_crd_outer.set_in_stream(crdhold_4.out_crd_outer(), crdhold_4)
        spaccumulator1_3_drop_crd_inner.set_in_stream(crdhold_4.out_crd_inner(), crdhold_4)
        spaccumulator1_3_drop_val.set_in_stream(mul_6.out_val(), mul_6)
        spaccumulator1_3.set_crd_outer(spaccumulator1_3_drop_crd_outer.out_val(), spaccumulator1_3_drop_crd_outer)
        spaccumulator1_3.set_crd_inner(spaccumulator1_3_drop_crd_inner.out_val(), spaccumulator1_3_drop_crd_inner)
        spaccumulator1_3.set_val(spaccumulator1_3_drop_val.out_val(), spaccumulator1_3_drop_val)
        fiberwrite_Xvals_0.set_input(spaccumulator1_3.out_val(), spaccumulator1_3)
        fiberwrite_X1_1.set_input(spaccumulator1_3.out_crd_inner(), spaccumulator1_3)
        fiberwrite_X0_2.set_input(spaccumulator1_3.out_crd_outer(), spaccumulator1_3)
        
        fiberlookup_Bi_19.update()
        fiberlookup_Bk_14.update()
        repsiggen_i_17.update()
        repeat_Ci_16.update()
        fiberlookup_Ck_15.update()
        intersectk_13.update()
        crdhold_5.update()
        fiberlookup_Cj_12.update()
        arrayvals_C_8.update()
        crdhold_4.update()
        repsiggen_j_10.update()
        repeat_Bj_9.update()
        arrayvals_B_7.update()
        mul_6.update()
        spaccumulator1_3_drop_crd_outer.update()
        spaccumulator1_3_drop_crd_inner.update()
        spaccumulator1_3_drop_val.update()
        spaccumulator1_3.update()
        fiberwrite_Xvals_0.update()
        fiberwrite_X1_1.update()
        fiberwrite_X0_2.update()
        done = fiberwrite_X0_2.out_done() and fiberwrite_X1_1.out_done() and fiberwrite_Xvals_0.out_done()
        time_cnt += 1
    fiberwrite_X0_2.autosize()
    fiberwrite_X1_1.autosize()
    fiberwrite_Xvals_0.autosize()
    cycles = time_cnt
    row_traffic = len(fiberwrite_X0_2.get_seg_arr()) + len(fiberwrite_X0_2.get_arr())
    cols_traffic = len(fiberwrite_X1_1.get_seg_arr()) + len(fiberwrite_X1_1.get_arr())
    if debug:
        print([fiberwrite_X0_2.get_arr()[fiberwrite_X0_2.get_seg_arr()[i]:fiberwrite_X0_2.get_seg_arr()[i+1]] for i in range(len(fiberwrite_X0_2.get_seg_arr()[:-1]))])
        print([fiberwrite_X1_1.get_arr()[fiberwrite_X1_1.get_seg_arr()[i]:fiberwrite_X1_1.get_seg_arr()[i+1]] for i in range(len(fiberwrite_X1_1.get_seg_arr()[:-1]))])
        print([len(fiberwrite_Xvals_0.get_arr()[fiberwrite_X1_1.get_seg_arr()[i]:fiberwrite_X1_1.get_seg_arr()[i+1]]) for i in range(len(fiberwrite_X1_1.get_seg_arr()[:-1]))])
        print("vals are ", len(fiberwrite_Xvals_0.get_arr()))
    return cycles, row_traffic, cols_traffic, len(fiberwrite_Xvals_0.get_arr())


def convertListFiberTree(data, shape, debug=False):
    crd0 = []
    seg1 = [0]
    crd1 = []
    seg2 = [0]
    crd2 = []
    seg3 = [0]
    crd3 = []
    vals = []
    assert shape[0] == len(data)
    assert shape[1] == len(data[0])
    data_shape = None
    for i in range(shape[0]):
        for k in range(shape[1]):
            if data[i][k] is not None:
                if len(crd0) == 0:
                    crd0.append(i)
                elif i != crd0[-1]:
                    crd0.append(i)
                    seg1.append(len(crd1))
                crd1.append(k)
                data_shape, tile_crds, tile_segs, tile_vals = data[i][k]
                seg2.append(seg2[-1] + tile_segs[0][1])
                temp = [x+i*data_shape[2] for x in tile_crds[0]]
                crd2.extend(temp)
                new_row_segs = [x + seg3[-1] for x in tile_segs[1][1:]]
                seg3.extend(new_row_segs)
                temp = [x+k*data_shape[3] for x in tile_crds[1]]
                crd3.extend(temp)
                vals.extend(tile_vals)
    if data_shape is None:
        return None, None, None, None
    seg1.append(len(crd1))
    assert len(seg1) == len(crd0)+1 
    assert seg1[-1] == len(crd1)
    assert len(seg2) == len(crd1)+1
    assert seg2[-1] == len(crd2)        
    assert len(seg3) == len(crd2)+1 
    assert seg3[-1] == len(crd3)
    assert len(crd3) == len(vals)
    if debug:
        print(crd0)
        print(seg1)
        print([crd1[seg1[x]:seg1[x+1]] for x in range(len(seg1[:-1]))])
        print(seg2)
        print([crd2[seg2[x]:seg2[x+1]] for x in range(len(seg2[:-1]))])
        # print([crd3[seg3[x]:seg3[x+1]] for x in range(len(seg3[:-1]))])    
    crds = [crd0, crd1, crd2, crd3]
    segs = [[0, len(crd0)], seg1, seg2, seg3]
    return data_shape, crds, segs, vals
                
def test_matmul_i0k0j0ikj2(B_data, C_data, shape, debug=False, backpressure=False, depth=10000, fill=0):
    B_data = convertListFiberTree(B_data, shape, debug=False)
    C_data = convertListFiberTree(C_data, [shape[1], shape[0]], debug=False)
    if B_data[0] is None or C_data[0] is None:
        return 0, 0, 0, 0
    B_shape, B_crds, B_segs, B_vals = B_data
    C_shape, C_crds, C_segs, C_vals = C_data
    B_crd0, B_crd1, B_crd2, B_crd3 = B_crds
    C_crd0, C_crd1, C_crd2, C_crd3 = C_crds
    B_seg0, B_seg1, B_seg2, B_seg3 = B_segs
    C_seg0, C_seg1, C_seg2, C_seg3 = C_segs    
    fiberlookup_Bi_19 = CompressedCrdRdScan(name="Bi", crd_arr=B_crd0, seg_arr=B_seg0, back_en=backpressure, depth=depth)
    fiberlookup_Bk_14 = CompressedCrdRdScan(name="Bk", crd_arr=B_crd1, seg_arr=B_seg1, back_en=backpressure, depth=depth)
    repsiggen_i_17 = RepeatSigGen(back_en=backpressure, depth=depth)
    repeat_Ci_16 = Repeat(back_en=backpressure, depth=depth)
    fiberlookup_Ck_15 = CompressedCrdRdScan(name="Ck", crd_arr=C_crd0, seg_arr=C_seg0, back_en=backpressure, depth=depth)
    intersectk_13 = Intersect2(back_en=backpressure, depth=depth)
    fiberlookup_Cj_12 = CompressedCrdRdScan(name="Cj", crd_arr=C_crd1, seg_arr=C_seg1, back_en=backpressure, depth=depth)
    repsiggen_j_10 = RepeatSigGen(back_en=backpressure, depth=depth)
    repeat_Bj_9 = Repeat(back_en=backpressure, depth=depth)
    fiberlookup_Bi_19_ = CompressedCrdRdScan(name="Bi", crd_arr=B_crd2, seg_arr=B_seg2, back_en=backpressure, depth=depth)
    fiberlookup_Bk_14_ = CompressedCrdRdScan(name="Bk", crd_arr=B_crd3, seg_arr=B_seg3, back_en=backpressure, depth=depth)
    repsiggen_i_17_ = RepeatSigGen(back_en=backpressure, depth=depth)
    repeat_Ci_16_ = Repeat(back_en=backpressure, depth=depth)
    # print("C seg details are ", C_seg2)
    fiberlookup_Ck_15_ = CompressedCrdRdScan(name="Ck", crd_arr=C_crd2, seg_arr=C_seg2, back_en=backpressure, depth=depth)
    intersectk_13_ = Intersect2(back_en=backpressure, depth=depth)
    fiberlookup_Cj_12_ = CompressedCrdRdScan(name="Cj", crd_arr=C_crd3, seg_arr=C_seg3, back_en=backpressure, depth=depth)
    repsiggen_j_10_ = RepeatSigGen(back_en=backpressure, depth=depth)
    repeat_Bj_9_ = Repeat(back_en=backpressure, depth=depth)
    crdhold_5 = CrdHold(back_en=backpressure, depth=depth)
    arrayvals_C_8 = Array(name="C", init_arr=C_vals, back_en=backpressure, depth=depth)
    crdhold_4 = CrdHold(back_en=backpressure, depth=depth)
    arrayvals_B_7 = Array(name="B", init_arr=B_vals, back_en=backpressure, depth=depth)
    mul_6 = Multiply2(back_en=backpressure, depth=depth)
    spaccumulator1_3 = SparseAccumulator1(back_en=backpressure, depth=depth)
    spaccumulator1_3_drop_crd_inner = StknDrop(back_en=backpressure, depth=depth)
    spaccumulator1_3_drop_crd_outer = StknDrop(back_en=backpressure, depth=depth)
    spaccumulator1_3_drop_val = StknDrop(back_en=backpressure, depth=depth)
    fiberwrite_Xvals_0 = ValsWrScan(name="vals", size=1 * B_shape[0] * C_shape[1], fill=fill, back_en=backpressure, depth=depth)
    fiberwrite_X1_1_ = CompressWrScan(name="X1", seg_size=B_shape[0]*B_shape[2]+1, size=B_shape[0]*C_shape[1]*B_shape[2]*C_shape[3],
                                      fill=fill, back_en=backpressure, depth=depth)
    fiberwrite_X0_2_ = CompressWrScan(name="X0", seg_size=2, size=B_shape[0]*B_shape[2], fill=fill, back_en=backpressure, depth=depth)
    fiberwrite_X1_1 = CompressWrScan(name="X1", seg_size=B_shape[0]+1, size=B_shape[0]*C_shape[1], fill=fill, back_en=backpressure, depth=depth)
    fiberwrite_X0_2 = CompressWrScan(name="X0", seg_size=2, size=B_shape[0], fill=fill, back_en=backpressure, depth=depth)
    in_ref_B = [0, 'D']
    in_ref_C = [0, 'D']
    done = False
    time_cnt = 0
    serial_in1 = []
    serial_in2 = []
    serial_in3 = []
    serial_in4 = []
    curr_cnt = -1
    while not done and time_cnt < TIMEOUT:
        if len(in_ref_B) > 0:
            fiberlookup_Bi_19.set_in_ref(in_ref_B.pop(0), "")
        repsiggen_i_17.set_istream(fiberlookup_Bi_19.out_crd(), fiberlookup_Bi_19)
        if len(in_ref_C) > 0:
            repeat_Ci_16.set_in_ref(in_ref_C.pop(0), "")
        repeat_Ci_16.set_in_repsig(repsiggen_i_17.out_repsig(), repsiggen_i_17)
        fiberlookup_Bk_14.set_in_ref(fiberlookup_Bi_19.out_ref(), fiberlookup_Bi_19)
        fiberlookup_Ck_15.set_in_ref(repeat_Ci_16.out_ref(), repeat_Ci_16)
        intersectk_13.set_in1(fiberlookup_Ck_15.out_ref(), fiberlookup_Ck_15.out_crd(), fiberlookup_Ck_15)
        intersectk_13.set_in2(fiberlookup_Bk_14.out_ref(), fiberlookup_Bk_14.out_crd(), fiberlookup_Bk_14)
        fiberlookup_Cj_12.set_in_ref(intersectk_13.out_ref1(), intersectk_13)
        repsiggen_j_10.set_istream(fiberlookup_Cj_12.out_crd(), fiberlookup_Cj_12)
        repeat_Bj_9.set_in_ref(intersectk_13.out_ref2(), intersectk_13)
        repeat_Bj_9.set_in_repsig(repsiggen_j_10.out_repsig(), repsiggen_j_10)
        fiberlookup_Bi_19_.set_in_ref(repeat_Bj_9.out_ref(), repeat_Bj_9)
        repsiggen_i_17_.set_istream(fiberlookup_Bi_19_.out_crd(), fiberlookup_Bi_19_)
        repeat_Ci_16_.set_in_ref(fiberlookup_Cj_12.out_ref(), fiberlookup_Cj_12)
        repeat_Ci_16_.set_in_repsig(repsiggen_i_17_.out_repsig(), repsiggen_i_17_)
        fiberlookup_Bk_14_.set_in_ref(fiberlookup_Bi_19_.out_ref(), fiberlookup_Bi_19_)
        fiberlookup_Ck_15_.set_in_ref(repeat_Ci_16_.out_ref(), repeat_Ci_16_)
        intersectk_13_.set_in1(fiberlookup_Ck_15_.out_ref(), fiberlookup_Ck_15_.out_crd(), fiberlookup_Ck_15_)
        intersectk_13_.set_in2(fiberlookup_Bk_14_.out_ref(), fiberlookup_Bk_14_.out_crd(), fiberlookup_Bk_14_)
        fiberlookup_Cj_12_.set_in_ref(intersectk_13_.out_ref1(), intersectk_13_)
        arrayvals_C_8.set_load(fiberlookup_Cj_12_.out_ref(), fiberlookup_Cj_12_)
        repsiggen_j_10_.set_istream(fiberlookup_Cj_12_.out_crd(), fiberlookup_Cj_12_)
        repeat_Bj_9_.set_in_ref(intersectk_13_.out_ref2(), intersectk_13_)
        repeat_Bj_9_.set_in_repsig(repsiggen_j_10_.out_repsig(), repsiggen_j_10_)
        arrayvals_B_7.set_load(repeat_Bj_9_.out_ref(), repeat_Bj_9_)
        mul_6.set_in1(arrayvals_B_7.out_val(), arrayvals_B_7)
        mul_6.set_in2(arrayvals_C_8.out_val(), arrayvals_C_8)
        crdhold_5.set_outer_crd(fiberlookup_Bi_19_.out_crd(), fiberlookup_Bi_19_)
        crdhold_5.set_inner_crd(intersectk_13_.out_crd(), intersectk_13_)
        crdhold_4.set_outer_crd(crdhold_5.out_crd_outer(), crdhold_5)
        crdhold_4.set_inner_crd(fiberlookup_Cj_12_.out_crd(), fiberlookup_Cj_12_)
        if debug:
            # Data information of the sparse acumulator
            if crdhold_4.out_crd_inner() != "":
                serial_in2.append(crdhold_4.out_crd_inner())
            if crdhold_4.out_crd_outer() != "":
                serial_in1.append(crdhold_4.out_crd_outer())
            if len(serial_in1) >0 and len(serial_in2) > 0:
                d1 = serial_in1.pop(0)
                d2 = serial_in2.pop(0)
                print(f"({d1},{d2}) {time_cnt}")

            
        spaccumulator1_3_drop_crd_outer.set_in_stream(crdhold_4.out_crd_outer(), crdhold_4)
        spaccumulator1_3_drop_crd_inner.set_in_stream(crdhold_4.out_crd_inner(), crdhold_4)
        spaccumulator1_3_drop_val.set_in_stream(mul_6.out_val(), mul_6)
        spaccumulator1_3.set_crd_outer(spaccumulator1_3_drop_crd_outer.out_val(), spaccumulator1_3_drop_crd_outer)
        spaccumulator1_3.set_crd_inner(spaccumulator1_3_drop_crd_inner.out_val(), spaccumulator1_3_drop_crd_inner)
        spaccumulator1_3.set_val(spaccumulator1_3_drop_val.out_val(), spaccumulator1_3_drop_val)
        if debug:
            # Data information of the sparse acumulator
            if spaccumulator1_3.out_crd_inner() != "":
                serial_in4.append(spaccumulator1_3.out_crd_inner())
            if spaccumulator1_3.out_crd_outer() != "":
                serial_in3.append(spaccumulator1_3.out_crd_outer())
            if len(serial_in3) >0 and len(serial_in4) > 0:
                d1 = serial_in3.pop(0)
                d2 = serial_in4.pop(0)
                print(f"\t({d1},{d2}) {time_cnt}")
        
        fiberwrite_Xvals_0.set_input(spaccumulator1_3.out_val(), spaccumulator1_3)
        fiberwrite_X1_1_.set_input(spaccumulator1_3.out_crd_inner(), spaccumulator1_3)
        fiberwrite_X0_2_.set_input(spaccumulator1_3.out_crd_outer(), spaccumulator1_3)
        fiberwrite_X1_1.set_input(fiberlookup_Cj_12.out_crd(), fiberlookup_Cj_12)
        fiberwrite_X0_2.set_input(fiberlookup_Bi_19.out_crd(), fiberlookup_Bi_19)
        
        fiberlookup_Bi_19.update()
        fiberlookup_Bk_14.update()
        repsiggen_i_17.update()
        repeat_Ci_16.update()
        fiberlookup_Ck_15.update()
        intersectk_13.update()
        fiberlookup_Cj_12.update()
        repsiggen_j_10.update()
        repeat_Bj_9.update()
        fiberlookup_Bi_19_.update()
        fiberlookup_Bk_14_.update()
        repsiggen_i_17_.update()
        repeat_Ci_16_.update()
        fiberlookup_Ck_15_.update()
        intersectk_13_.update()
        fiberlookup_Cj_12_.update()
        repsiggen_j_10_.update()
        repeat_Bj_9_.update()
        crdhold_5.update()
        arrayvals_C_8.update()
        crdhold_4.update()
        arrayvals_B_7.update()
        mul_6.update()
        spaccumulator1_3_drop_crd_outer.update()
        spaccumulator1_3_drop_crd_inner.update()
        spaccumulator1_3_drop_val.update()
        spaccumulator1_3.update()
        fiberwrite_Xvals_0.update()
        fiberwrite_X1_1_.update()
        fiberwrite_X0_2_.update()
        fiberwrite_X1_1.update()
        fiberwrite_X0_2.update()
        done = fiberwrite_X0_2.out_done() and fiberwrite_X1_1.out_done() and fiberwrite_X0_2_.out_done()\
            and fiberwrite_X1_1_.out_done() and fiberwrite_Xvals_0.out_done()
        time_cnt += 1

    fiberwrite_X0_2.autosize()
    fiberwrite_X1_1.autosize()
    fiberwrite_X0_2_.autosize()
    fiberwrite_X1_1_.autosize()
    fiberwrite_Xvals_0.autosize()
    if debug:
        print("_____")
        print("seg array sizes are ", len(fiberwrite_X0_2.get_seg_arr()), len(fiberwrite_X1_1.get_seg_arr()), len(fiberwrite_X0_2_.get_seg_arr()), len(fiberwrite_X1_1_.get_seg_arr()))
        print([fiberwrite_X0_2.get_arr()[fiberwrite_X0_2.get_seg_arr()[i]:fiberwrite_X0_2.get_seg_arr()[i+1]] for i in range(len(fiberwrite_X0_2.get_seg_arr()[:-1]))])
        print([fiberwrite_X1_1.get_arr()[fiberwrite_X1_1.get_seg_arr()[i]:fiberwrite_X1_1.get_seg_arr()[i+1]] for i in range(len(fiberwrite_X1_1.get_seg_arr()[:-1]))])
        print([fiberwrite_X0_2_.get_arr()[fiberwrite_X0_2_.get_seg_arr()[i]:fiberwrite_X0_2_.get_seg_arr()[i+1]] for i in range(len(fiberwrite_X0_2_.get_seg_arr()[:-1]))])
        print([fiberwrite_X1_1_.get_arr()[fiberwrite_X1_1_.get_seg_arr()[i]:fiberwrite_X1_1_.get_seg_arr()[i+1]] for i in range(len(fiberwrite_X1_1_.get_seg_arr()[:-1]))])
        print([len(fiberwrite_Xvals_0.get_arr()[fiberwrite_X1_1_.get_seg_arr()[i]:fiberwrite_X1_1_.get_seg_arr()[i+1]]) for i in range(len(fiberwrite_X1_1_.get_seg_arr()[:-1]))])
        print("vals check ", len(fiberwrite_Xvals_0.get_arr()))
    cycles = time_cnt
    row_traffic = len(fiberwrite_X0_2.get_seg_arr()) + len(fiberwrite_X0_2.get_arr()) + len(fiberwrite_X0_2_.get_seg_arr()) + len(fiberwrite_X0_2_.get_arr())
    cols_traffic = len(fiberwrite_X1_1.get_seg_arr()) + len(fiberwrite_X1_1.get_arr()) + len(fiberwrite_X1_1_.get_seg_arr()) + len(fiberwrite_X1_1_.get_arr())
    return cycles, row_traffic, cols_traffic, len(fiberwrite_Xvals_0.get_arr())