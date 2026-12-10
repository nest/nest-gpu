"""Python interface for NESTGPU"""

import ctypes
import ctypes.util
import gc
import os
import pathlib
import platform
import sys
import typing
import unicodedata
import warnings
from functools import cache, partial, wraps

from . import ll_sapi
from . import spatial_functors as spatial

print("\n              -- NEST GPU --\n")
print("  Copyright (C) 2021 The NEST Initiative\n")
print(" This program is provided AS IS and comes with")
print(" NO WARRANTY. See the file LICENSE for details.\n")
print(" Homepage: https://github.com/nest/nest-gpu")
print()


_nestgpu = ctypes.CDLL(str(pathlib.Path(__file__).parent / "libnestgpu.so"))

c_float_p = ctypes.POINTER(ctypes.c_float)
c_int_p = ctypes.POINTER(ctypes.c_int)
c_int64_p = ctypes.POINTER(ctypes.c_int64)
c_char_p = ctypes.POINTER(ctypes.c_char)
c_void_p = ctypes.c_void_p
c_int_pp = ctypes.POINTER(ctypes.POINTER(ctypes.c_int))
c_float_pp = ctypes.POINTER(ctypes.POINTER(ctypes.c_float))
c_float_ppp = ctypes.POINTER(ctypes.POINTER(ctypes.POINTER(ctypes.c_float)))


class ConnectionList(object):
    def __init__(self, conn_list):
        if (type(conn_list) != list) & (type(conn_list) != tuple):
            raise ValueError(
                "ConnectionList object can be initialized only"
                " with a list or a tuple of connection indexes"
            )
        self.conn_list = conn_list

    def __getitem__(self, i):
        if type(i) == slice:
            return ConnectionList(self.conn_list[i])
        elif type(i) == int:
            return ConnectionList([self.conn_list[i]])
        else:
            raise ValueError("ConnectionList index error")

    def __len__(self):
        return len(self.conn_list)

    def ToList(self):
        return self.conn_list


class NodeSeq(object):
    def __init__(self, i0, n=1):
        if i0 == None:
            i0 = 0
            n = 0  # -1
        self.i0 = i0
        self.n = n

    def Subseq(self, first, last):
        if last < 0 and last >= -self.n:
            last = last % self.n
        if first < 0 | last < first:
            raise ValueError("Sequence subset range error")
        if last >= self.n:
            raise ValueError("Sequence subset out of range")
        return NodeSeq(self.i0 + first, last - first + 1)

    def __getitem__(self, i):
        if type(i) == slice:
            if i.step != None:
                raise ValueError("Subsequence cannot have a step")
            return self.Subseq(i.start, i.stop - 1)

        if i < -self.n:
            raise ValueError("Sequence index error")
        if i >= self.n:
            raise ValueError("Sequence index out of range")
        if i < 0:
            i = i % self.n
        return self.i0 + i

    def ToList(self):
        return list(range(self.i0, self.i0 + self.n))

    def __len__(self):
        return self.n


class RemoteNodeSeq(object):
    def __init__(self, i_host=0, node_seq=NodeSeq(None)):
        self.i_host = i_host
        self.node_seq = node_seq


class SynGroup(object):
    def __init__(self, i_syn_group):
        self.i_syn_group = i_syn_group


distribution_dict = {
    "none": 0,
    "array": 1,
    "normal": 2,
    "normal_clipped": 3,
    "lognormal_clipped": 4,
}


# the following must match the enum NestedLoopAlgo in nested_loop.h
class NestedLoopAlgo:
    BlockStep = 0
    CumulSum = 1
    Simple = 2
    ParallelInner = 3
    ParallelOuter = 4
    Frame1D = 5
    Frame2D = 6
    Smart1D = 7
    Smart2D = 8


def to_byte_str(s):
    if type(s) == str:
        return s.encode("ascii")
    elif type(s) == bytes:
        return s
    else:
        raise ValueError("Variable cannot be converted to string")


def to_def_str(s):
    if sys.version_info >= (3, 0):
        return s.decode("utf-8")
    else:
        return s


def waitenter(val):
    if sys.version_info >= (3, 0):
        return input(val)
    else:
        return raw_input(val)


conn_rule_name = (
    "one_to_one",
    "all_to_all",
    "fixed_total_number",
    "fixed_indegree",
    "fixed_outdegree",
)

NESTGPU_GetErrorMessage = _nestgpu.NESTGPU_GetErrorMessage
NESTGPU_GetErrorMessage.restype = ctypes.POINTER(ctypes.c_char)


def GetErrorMessage():
    "Get error message from NESTGPU exception"
    message = ctypes.cast(NESTGPU_GetErrorMessage(), ctypes.c_char_p).value
    return message


NESTGPU_GetErrorCode = _nestgpu.NESTGPU_GetErrorCode
NESTGPU_GetErrorCode.restype = ctypes.c_ubyte


def GetErrorCode():
    "Get error code from NESTGPU exception"
    return NESTGPU_GetErrorCode()


NESTGPU_SetOnException = _nestgpu.NESTGPU_SetOnException
NESTGPU_SetOnException.argtypes = (ctypes.c_int,)


def SetOnException(on_exception):
    "Define whether handle exceptions (1) or exit (0) in case of errors"
    return NESTGPU_SetOnException(ctypes.c_int(on_exception))


SetOnException(1)

NESTGPU_SetRandomSeed = _nestgpu.NESTGPU_SetRandomSeed
NESTGPU_SetRandomSeed.argtypes = (ctypes.c_ulonglong,)
NESTGPU_SetRandomSeed.restype = ctypes.c_int


def SetRandomSeed(seed):
    "Set seed for random number generation"
    ret = NESTGPU_SetRandomSeed(ctypes.c_ulonglong(seed))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetTimeResolution = _nestgpu.NESTGPU_SetTimeResolution
NESTGPU_SetTimeResolution.argtypes = (ctypes.c_float,)
NESTGPU_SetTimeResolution.restype = ctypes.c_int


def SetTimeResolution(time_res):
    "Set time resolution in ms"
    ret = NESTGPU_SetTimeResolution(ctypes.c_float(time_res))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetTimeResolution = _nestgpu.NESTGPU_GetTimeResolution
NESTGPU_GetTimeResolution.restype = ctypes.c_float


def GetTimeResolution():
    "Get time resolution in ms"
    ret = NESTGPU_GetTimeResolution()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetMaxSpikeBufferSize = _nestgpu.NESTGPU_SetMaxSpikeBufferSize
NESTGPU_SetMaxSpikeBufferSize.argtypes = (ctypes.c_int,)
NESTGPU_SetMaxSpikeBufferSize.restype = ctypes.c_int


def SetMaxSpikeBufferSize(max_size):
    "Set maximum size of spike buffer per node"
    ret = NESTGPU_SetMaxSpikeBufferSize(ctypes.c_int(max_size))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetMaxSpikeBufferSize = _nestgpu.NESTGPU_GetMaxSpikeBufferSize
NESTGPU_GetMaxSpikeBufferSize.restype = ctypes.c_int


def GetMaxSpikeBufferSize():
    "Get maximum size of spike buffer per node"
    ret = NESTGPU_GetMaxSpikeBufferSize()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetSimTime = _nestgpu.NESTGPU_SetSimTime
NESTGPU_SetSimTime.argtypes = (ctypes.c_float,)
NESTGPU_SetSimTime.restype = ctypes.c_int


def SetSimTime(sim_time):
    "Set neural activity simulated time in ms"
    ret = NESTGPU_SetSimTime(ctypes.c_float(sim_time))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetVerbosityLevel = _nestgpu.NESTGPU_SetVerbosityLevel
NESTGPU_SetVerbosityLevel.argtypes = (ctypes.c_int,)
NESTGPU_SetVerbosityLevel.restype = ctypes.c_int


def SetVerbosityLevel(verbosity_level):
    "Set verbosity level"
    ret = NESTGPU_SetVerbosityLevel(ctypes.c_int(verbosity_level))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNestedLoopAlgo = _nestgpu.NESTGPU_SetNestedLoopAlgo
NESTGPU_SetNestedLoopAlgo.argtypes = (ctypes.c_int,)
NESTGPU_SetNestedLoopAlgo.restype = ctypes.c_int


def SetNestedLoopAlgo(nested_loop_algo):
    "Set CUDA nested loop algorithm"
    ret = NESTGPU_SetNestedLoopAlgo(ctypes.c_int(nested_loop_algo))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_Create = _nestgpu.NESTGPU_Create
NESTGPU_Create.argtypes = (c_char_p, ctypes.c_int, ctypes.c_int)
NESTGPU_Create.restype = ctypes.c_int


def Create(model_name, n_node=1, n_ports=1, status_dict=None):
    "Create a neuron group"
    if type(status_dict) == dict:
        node_group = Create(model_name, n_node, n_ports)
        SetStatus(node_group, status_dict)
        return node_group

    elif status_dict != None:
        raise ValueError("Wrong argument in Create")

    c_model_name = ctypes.create_string_buffer(
        to_byte_str(model_name), len(model_name) + 1
    )
    i_node = NESTGPU_Create(c_model_name, ctypes.c_int(n_node), ctypes.c_int(n_ports))
    ret = NodeSeq(i_node, n_node)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_CreateRecord = _nestgpu.NESTGPU_CreateRecord
NESTGPU_CreateRecord.argtypes = (
    c_char_p,
    ctypes.POINTER(c_char_p),
    c_int_p,
    c_int_p,
    ctypes.c_int,
)
NESTGPU_CreateRecord.restype = ctypes.c_int


def CreateRecord(file_name, var_name_list, i_node_list, i_port_list):
    "Create a record of neuron variables"
    n_node = len(i_node_list)
    c_file_name = ctypes.create_string_buffer(
        to_byte_str(file_name), len(file_name) + 1
    )
    array_int_type = ctypes.c_int * n_node
    array_char_pt_type = c_char_p * n_node
    c_var_name_list = []
    for i in range(n_node):
        c_var_name = ctypes.create_string_buffer(
            to_byte_str(var_name_list[i]), len(var_name_list[i]) + 1
        )
        c_var_name_list.append(c_var_name)

    ret = NESTGPU_CreateRecord(
        c_file_name,
        array_char_pt_type(*c_var_name_list),
        array_int_type(*i_node_list),
        array_int_type(*i_port_list),
        ctypes.c_int(n_node),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetRecordDataRows = _nestgpu.NESTGPU_GetRecordDataRows
NESTGPU_GetRecordDataRows.argtypes = (ctypes.c_int,)
NESTGPU_GetRecordDataRows.restype = ctypes.c_int


def GetRecordDataRows(i_record):
    "Get record n. of rows"
    ret = NESTGPU_GetRecordDataRows(ctypes.c_int(i_record))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetRecordDataColumns = _nestgpu.NESTGPU_GetRecordDataColumns
NESTGPU_GetRecordDataColumns.argtypes = (ctypes.c_int,)
NESTGPU_GetRecordDataColumns.restype = ctypes.c_int


def GetRecordDataColumns(i_record):
    "Get record n. of columns"
    ret = NESTGPU_GetRecordDataColumns(ctypes.c_int(i_record))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetRecordData = _nestgpu.NESTGPU_GetRecordData
NESTGPU_GetRecordData.argtypes = (ctypes.c_int,)
NESTGPU_GetRecordData.restype = ctypes.POINTER(c_float_p)


def GetRecordData(i_record):
    "Get record data"
    data_arr_pt = NESTGPU_GetRecordData(ctypes.c_int(i_record))
    nr = GetRecordDataRows(i_record)
    nc = GetRecordDataColumns(i_record)
    data_list = []
    for ir in range(nr):
        row_list = []
        for ic in range(nc):
            row_list.append(data_arr_pt[ir][ic])

        data_list.append(row_list)

    ret = data_list
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronScalParam = _nestgpu.NESTGPU_SetNeuronScalParam
NESTGPU_SetNeuronScalParam.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    c_char_p,
    ctypes.c_float,
)
NESTGPU_SetNeuronScalParam.restype = ctypes.c_int


def SetNeuronScalParam(i_node, n_node, param_name, val):
    "Set neuron scalar parameter value"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetNeuronScalParam(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_param_name, ctypes.c_float(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronArrayParam = _nestgpu.NESTGPU_SetNeuronArrayParam
NESTGPU_SetNeuronArrayParam.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    c_char_p,
    c_float_p,
    ctypes.c_int,
)
NESTGPU_SetNeuronArrayParam.restype = ctypes.c_int


def SetNeuronArrayParam(i_node, n_node, param_name, param_list):
    "Set neuron array parameter value"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    array_size = len(param_list)
    array_float_type = ctypes.c_float * array_size
    ret = NESTGPU_SetNeuronArrayParam(
        ctypes.c_int(i_node),
        ctypes.c_int(n_node),
        c_param_name,
        array_float_type(*param_list),
        ctypes.c_int(array_size),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtScalParam = _nestgpu.NESTGPU_SetNeuronPtScalParam
NESTGPU_SetNeuronPtScalParam.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    c_char_p,
    ctypes.c_float,
)
NESTGPU_SetNeuronPtScalParam.restype = ctypes.c_int


def SetNeuronPtScalParam(nodes, param_name, val):
    "Set neuron list scalar parameter value"
    n_node = len(nodes)
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    ret = NESTGPU_SetNeuronPtScalParam(
        node_pt, ctypes.c_int(n_node), c_param_name, ctypes.c_float(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtArrayParam = _nestgpu.NESTGPU_SetNeuronPtArrayParam
NESTGPU_SetNeuronPtArrayParam.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    c_char_p,
    c_float_p,
    ctypes.c_int,
)
NESTGPU_SetNeuronPtArrayParam.restype = ctypes.c_int


def SetNeuronPtArrayParam(nodes, param_name, param_list):
    "Set neuron list array parameter value"
    n_node = len(nodes)
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)

    array_size = len(param_list)
    array_float_type = ctypes.c_float * array_size
    ret = NESTGPU_SetNeuronPtArrayParam(
        node_pt,
        ctypes.c_int(n_node),
        c_param_name,
        array_float_type(*param_list),
        ctypes.c_int(array_size),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronScalParam = _nestgpu.NESTGPU_IsNeuronScalParam
NESTGPU_IsNeuronScalParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronScalParam.restype = ctypes.c_int


def IsNeuronScalParam(i_node, param_name):
    "Check name of neuron scalar parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsNeuronScalParam(ctypes.c_int(i_node), c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronPortParam = _nestgpu.NESTGPU_IsNeuronPortParam
NESTGPU_IsNeuronPortParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronPortParam.restype = ctypes.c_int


def IsNeuronPortParam(i_node, param_name):
    "Check name of neuron scalar parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsNeuronPortParam(ctypes.c_int(i_node), c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronArrayParam = _nestgpu.NESTGPU_IsNeuronArrayParam
NESTGPU_IsNeuronArrayParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronArrayParam.restype = ctypes.c_int


def IsNeuronArrayParam(i_node, param_name):
    "Check name of neuron scalar parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsNeuronArrayParam(ctypes.c_int(i_node), c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronGroupParam = _nestgpu.NESTGPU_IsNeuronGroupParam
NESTGPU_IsNeuronGroupParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronGroupParam.restype = ctypes.c_int


def IsNeuronGroupParam(i_node, param_name):
    "Check name of neuron scalar parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsNeuronGroupParam(ctypes.c_int(i_node), c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronIntVar = _nestgpu.NESTGPU_SetNeuronIntVar
NESTGPU_SetNeuronIntVar.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p, ctypes.c_int)
NESTGPU_SetNeuronIntVar.restype = ctypes.c_int


def SetNeuronIntVar(i_node, n_node, var_name, val):
    "Set neuron integer variable value"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_SetNeuronIntVar(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_var_name, ctypes.c_int(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronScalVar = _nestgpu.NESTGPU_SetNeuronScalVar
NESTGPU_SetNeuronScalVar.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    c_char_p,
    ctypes.c_float,
)
NESTGPU_SetNeuronScalVar.restype = ctypes.c_int


def SetNeuronScalVar(i_node, n_node, var_name, val):
    "Set neuron scalar variable value"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_SetNeuronScalVar(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_var_name, ctypes.c_float(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronArrayVar = _nestgpu.NESTGPU_SetNeuronArrayVar
NESTGPU_SetNeuronArrayVar.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    c_char_p,
    c_float_p,
    ctypes.c_int,
)
NESTGPU_SetNeuronArrayVar.restype = ctypes.c_int


def SetNeuronArrayVar(i_node, n_node, var_name, var_list):
    "Set neuron array variable value"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    array_size = len(var_list)
    array_float_type = ctypes.c_float * array_size
    ret = NESTGPU_SetNeuronArrayVar(
        ctypes.c_int(i_node),
        ctypes.c_int(n_node),
        c_var_name,
        array_float_type(*var_list),
        ctypes.c_int(array_size),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtIntVar = _nestgpu.NESTGPU_SetNeuronPtIntVar
NESTGPU_SetNeuronPtIntVar.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    c_char_p,
    ctypes.c_int,
)
NESTGPU_SetNeuronPtIntVar.restype = ctypes.c_int


def SetNeuronPtIntVar(nodes, var_name, val):
    "Set neuron list integer variable value"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)

    ret = NESTGPU_SetNeuronPtIntVar(
        node_pt, ctypes.c_int(n_node), c_var_name, ctypes.c_int(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtScalVar = _nestgpu.NESTGPU_SetNeuronPtScalVar
NESTGPU_SetNeuronPtScalVar.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    c_char_p,
    ctypes.c_float,
)
NESTGPU_SetNeuronPtScalVar.restype = ctypes.c_int


def SetNeuronPtScalVar(nodes, var_name, val):
    "Set neuron list scalar variable value"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)

    ret = NESTGPU_SetNeuronPtScalVar(
        node_pt, ctypes.c_int(n_node), c_var_name, ctypes.c_float(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtArrayVar = _nestgpu.NESTGPU_SetNeuronPtArrayVar
NESTGPU_SetNeuronPtArrayVar.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    c_char_p,
    c_float_p,
    ctypes.c_int,
)
NESTGPU_SetNeuronPtArrayVar.restype = ctypes.c_int


def SetNeuronPtArrayVar(nodes, var_name, var_list):
    "Set neuron list array variable value"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)

    array_size = len(var_list)
    array_float_type = ctypes.c_float * array_size
    ret = NESTGPU_SetNeuronPtArrayVar(
        node_pt,
        ctypes.c_int(n_node),
        c_var_name,
        array_float_type(*var_list),
        ctypes.c_int(array_size),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


#####################################################################

NESTGPU_SetNeuronScalParamDistr = _nestgpu.NESTGPU_SetNeuronScalParamDistr
NESTGPU_SetNeuronScalParamDistr.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronScalParamDistr.restype = ctypes.c_int


def SetNeuronScalParamDistr(i_node, n_node, param_name):
    "Set neuron scalar parameter value using distribution or array"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetNeuronScalParamDistr(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_param_name
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronScalVarDistr = _nestgpu.NESTGPU_SetNeuronScalVarDistr
NESTGPU_SetNeuronScalVarDistr.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronScalVarDistr.restype = ctypes.c_int


def SetNeuronScalVarDistr(i_node, n_node, var_name):
    "Set neuron scalar variable using distribution or array"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_SetNeuronScalVarDistr(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_var_name
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPortParamDistr = _nestgpu.NESTGPU_SetNeuronPortParamDistr
NESTGPU_SetNeuronPortParamDistr.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronPortParamDistr.restype = ctypes.c_int


def SetNeuronPortParamDistr(i_node, n_node, param_name):
    "Set neuron port parameter value using distribution or array"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetNeuronPortParamDistr(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_param_name
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPortVarDistr = _nestgpu.NESTGPU_SetNeuronPortVarDistr
NESTGPU_SetNeuronPortVarDistr.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronPortVarDistr.restype = ctypes.c_int


def SetNeuronPortVarDistr(i_node, n_node, var_name):
    "Set neuron port variable using distribution or array"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_SetNeuronPortVarDistr(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_var_name
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


#####################################################################

# SetNeuronPtScalParamDistr(nodes, var_name)
# SetNeuronPtScalVarDistr(nodes, var_name)
# SetNeuronPtPortParamDistr(nodes, var_name)
# SetNeuronPtPortVarDistr(nodes, var_name)

NESTGPU_SetNeuronPtScalParamDistr = _nestgpu.NESTGPU_SetNeuronPtScalParamDistr
NESTGPU_SetNeuronPtScalParamDistr.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronPtScalParamDistr.restype = ctypes.c_int


def SetNeuronPtScalParamDistr(nodes, param_name):
    "Set neuron list scalar parameter using distribution or array"
    n_node = len(nodes)
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    ret = NESTGPU_SetNeuronPtScalParamDistr(node_pt, ctypes.c_int(n_node), c_param_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtScalVarDistr = _nestgpu.NESTGPU_SetNeuronPtScalVarDistr
NESTGPU_SetNeuronPtScalVarDistr.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronPtScalVarDistr.restype = ctypes.c_int


def SetNeuronPtScalVarDistr(nodes, var_name):
    "Set neuron list scalar variable using distribution or array"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    ret = NESTGPU_SetNeuronPtScalVarDistr(node_pt, ctypes.c_int(n_node), c_var_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtPortParamDistr = _nestgpu.NESTGPU_SetNeuronPtPortParamDistr
NESTGPU_SetNeuronPtPortParamDistr.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronPtPortParamDistr.restype = ctypes.c_int


def SetNeuronPtPortParamDistr(nodes, param_name):
    "Set neuron list port parameter using distribution or array"
    n_node = len(nodes)
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    ret = NESTGPU_SetNeuronPtPortParamDistr(node_pt, ctypes.c_int(n_node), c_param_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronPtPortVarDistr = _nestgpu.NESTGPU_SetNeuronPtPortVarDistr
NESTGPU_SetNeuronPtPortVarDistr.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_SetNeuronPtPortVarDistr.restype = ctypes.c_int


def SetNeuronPtPortVarDistr(nodes, var_name):
    "Set neuron list port variable using distribution or array"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    ret = NESTGPU_SetNeuronPtPortVarDistr(node_pt, ctypes.c_int(n_node), c_var_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


#####################################################################

NESTGPU_SetDistributionIntParam = _nestgpu.NESTGPU_SetDistributionIntParam
NESTGPU_SetDistributionIntParam.argtypes = (c_char_p, ctypes.c_int)
NESTGPU_SetDistributionIntParam.restype = ctypes.c_int


def SetDistributionIntParam(param_name, val):
    "Set distribution integer parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetDistributionIntParam(c_param_name, ctypes.c_int(val))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetDistributionScalParam = _nestgpu.NESTGPU_SetDistributionScalParam
NESTGPU_SetDistributionScalParam.argtypes = (c_char_p, ctypes.c_float)
NESTGPU_SetDistributionScalParam.restype = ctypes.c_int


def SetDistributionScalParam(param_name, val):
    "Set distribution scalar parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetDistributionScalParam(c_param_name, ctypes.c_float(val))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetDistributionVectParam = _nestgpu.NESTGPU_SetDistributionVectParam
NESTGPU_SetDistributionVectParam.argtypes = (c_char_p, ctypes.c_float, ctypes.c_int)
NESTGPU_SetDistributionVectParam.restype = ctypes.c_int


def SetDistributionVectParam(param_name, val, i):
    "Set distribution vector parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetDistributionVectParam(
        c_param_name, ctypes.c_float(val), ctypes.c_int(i)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


# SetDistributionFloatPtParam("array_pt", array_pt)
NESTGPU_SetDistributionFloatPtParam = _nestgpu.NESTGPU_SetDistributionFloatPtParam
NESTGPU_SetDistributionFloatPtParam.argtypes = (c_char_p, ctypes.c_void_p)
NESTGPU_SetDistributionFloatPtParam.restype = ctypes.c_int


def SetDistributionFloatPtParam(param_name, arr):
    "Set distribution pointer to float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    if (type(arr) is list) | (type(arr) is tuple):
        arr = (ctypes.c_float * len(arr))(*arr)
    arr_pt = ctypes.cast(arr, ctypes.c_void_p)
    ret = NESTGPU_SetDistributionFloatPtParam(c_param_name, arr_pt)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsDistributionFloatParam = _nestgpu.NESTGPU_IsDistributionFloatParam
NESTGPU_IsDistributionFloatParam.argtypes = (c_char_p,)
NESTGPU_IsDistributionFloatParam.restype = ctypes.c_int


def IsDistributionFloatParam(param_name):
    "Check name of distribution float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsDistributionFloatParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


#####################################################################

NESTGPU_IsNeuronIntVar = _nestgpu.NESTGPU_IsNeuronIntVar
NESTGPU_IsNeuronIntVar.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronIntVar.restype = ctypes.c_int


def IsNeuronIntVar(i_node, var_name):
    "Check name of neuron integer variable"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_IsNeuronIntVar(ctypes.c_int(i_node), c_var_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronScalVar = _nestgpu.NESTGPU_IsNeuronScalVar
NESTGPU_IsNeuronScalVar.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronScalVar.restype = ctypes.c_int


def IsNeuronScalVar(i_node, var_name):
    "Check name of neuron scalar variable"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_IsNeuronScalVar(ctypes.c_int(i_node), c_var_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronPortVar = _nestgpu.NESTGPU_IsNeuronPortVar
NESTGPU_IsNeuronPortVar.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronPortVar.restype = ctypes.c_int


def IsNeuronPortVar(i_node, var_name):
    "Check name of neuron scalar variable"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_IsNeuronPortVar(ctypes.c_int(i_node), c_var_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsNeuronArrayVar = _nestgpu.NESTGPU_IsNeuronArrayVar
NESTGPU_IsNeuronArrayVar.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsNeuronArrayVar.restype = ctypes.c_int


def IsNeuronArrayVar(i_node, var_name):
    "Check name of neuron array variable"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_IsNeuronArrayVar(ctypes.c_int(i_node), c_var_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronParamSize = _nestgpu.NESTGPU_GetNeuronParamSize
NESTGPU_GetNeuronParamSize.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_GetNeuronParamSize.restype = ctypes.c_int


def GetNeuronParamSize(i_node, param_name):
    "Get neuron parameter array size"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_GetNeuronParamSize(ctypes.c_int(i_node), c_param_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronParam = _nestgpu.NESTGPU_GetNeuronParam
NESTGPU_GetNeuronParam.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_GetNeuronParam.restype = c_float_p


def GetNeuronParam(i_node, n_node, param_name):
    "Get neuron parameter value"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    data_pt = NESTGPU_GetNeuronParam(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_param_name
    )

    array_size = GetNeuronParamSize(i_node, param_name)
    data_list = []
    for i_node in range(n_node):
        if array_size > 1:
            row_list = []
            for i in range(array_size):
                row_list.append(data_pt[i_node * array_size + i])
        else:
            row_list = data_pt[i_node]
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronPtParam = _nestgpu.NESTGPU_GetNeuronPtParam
NESTGPU_GetNeuronPtParam.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_GetNeuronPtParam.restype = c_float_p


def GetNeuronPtParam(nodes, param_name):
    "Get neuron list scalar parameter value"
    n_node = len(nodes)
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    data_pt = NESTGPU_GetNeuronPtParam(node_pt, ctypes.c_int(n_node), c_param_name)
    array_size = GetNeuronParamSize(nodes[0], param_name)

    data_list = []
    for i_node in range(n_node):
        if array_size > 1:
            row_list = []
            for i in range(array_size):
                row_list.append(data_pt[i_node * array_size + i])
        else:
            row_list = data_pt[i_node]
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetArrayParam = _nestgpu.NESTGPU_GetArrayParam
NESTGPU_GetArrayParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_GetArrayParam.restype = c_float_p


def GetArrayParam(i_node, n_node, param_name):
    "Get neuron array parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    data_list = []
    for j_node in range(n_node):
        i_node1 = i_node + j_node
        row_list = []
        data_pt = NESTGPU_GetArrayParam(ctypes.c_int(i_node1), c_param_name)
        array_size = GetNeuronParamSize(i_node1, param_name)
        for i in range(array_size):
            row_list.append(data_pt[i])
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def GetNeuronListArrayParam(node_list, param_name):
    "Get neuron array parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    data_list = []
    for i_node in node_list:
        row_list = []
        data_pt = NESTGPU_GetArrayParam(ctypes.c_int(i_node), c_param_name)
        array_size = GetNeuronParamSize(i_node, param_name)
        for i in range(array_size):
            row_list.append(data_pt[i])
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronGroupParam = _nestgpu.NESTGPU_GetNeuronGroupParam
NESTGPU_GetNeuronGroupParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_GetNeuronGroupParam.restype = ctypes.c_float


def GetNeuronGroupParam(i_node, param_name):
    "Check name of neuron group parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_GetNeuronGroupParam(ctypes.c_int(i_node), c_param_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


# xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
NESTGPU_GetNeuronVarSize = _nestgpu.NESTGPU_GetNeuronVarSize
NESTGPU_GetNeuronVarSize.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_GetNeuronVarSize.restype = ctypes.c_int


def GetNeuronVarSize(i_node, var_name):
    "Get neuron variable array size"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    ret = NESTGPU_GetNeuronVarSize(ctypes.c_int(i_node), c_var_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronIntVar = _nestgpu.NESTGPU_GetNeuronIntVar
NESTGPU_GetNeuronIntVar.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_GetNeuronIntVar.restype = c_int_p


def GetNeuronIntVar(i_node, n_node, var_name):
    "Get neuron integer variable value"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    data_pt = NESTGPU_GetNeuronIntVar(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_var_name
    )

    data_list = []
    for i_node in range(n_node):
        data_list.append([data_pt[i_node]])

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronVar = _nestgpu.NESTGPU_GetNeuronVar
NESTGPU_GetNeuronVar.argtypes = (ctypes.c_int, ctypes.c_int, c_char_p)
NESTGPU_GetNeuronVar.restype = c_float_p


def GetNeuronVar(i_node, n_node, var_name):
    "Get neuron variable value"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    data_pt = NESTGPU_GetNeuronVar(
        ctypes.c_int(i_node), ctypes.c_int(n_node), c_var_name
    )

    array_size = GetNeuronVarSize(i_node, var_name)

    data_list = []
    for i_node in range(n_node):
        if array_size > 1:
            row_list = []
            for i in range(array_size):
                row_list.append(data_pt[i_node * array_size + i])
        else:
            row_list = data_pt[i_node]
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronPtIntVar = _nestgpu.NESTGPU_GetNeuronPtIntVar
NESTGPU_GetNeuronPtIntVar.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_GetNeuronPtIntVar.restype = c_int_p


def GetNeuronPtIntVar(nodes, var_name):
    "Get neuron list integer variable value"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    data_pt = NESTGPU_GetNeuronPtIntVar(node_pt, ctypes.c_int(n_node), c_var_name)
    data_list = []
    for i_node in range(n_node):
        data_list.append([data_pt[i_node]])

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNeuronPtVar = _nestgpu.NESTGPU_GetNeuronPtVar
NESTGPU_GetNeuronPtVar.argtypes = (ctypes.c_void_p, ctypes.c_int, c_char_p)
NESTGPU_GetNeuronPtVar.restype = c_float_p


def GetNeuronPtVar(nodes, var_name):
    "Get neuron list scalar variable value"
    n_node = len(nodes)
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    node_arr = (ctypes.c_int * len(nodes))(*nodes)
    node_pt = ctypes.cast(node_arr, ctypes.c_void_p)
    data_pt = NESTGPU_GetNeuronPtVar(node_pt, ctypes.c_int(n_node), c_var_name)
    array_size = GetNeuronVarSize(nodes[0], var_name)

    data_list = []

    for i_node in range(n_node):
        if array_size > 1:
            row_list = []
            for i in range(array_size):
                row_list.append(data_pt[i_node * array_size + i])
        else:
            row_list = data_pt[i_node]
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetArrayVar = _nestgpu.NESTGPU_GetArrayVar
NESTGPU_GetArrayVar.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_GetArrayVar.restype = c_float_p


def GetArrayVar(i_node, n_node, var_name):
    "Get neuron array variable"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    data_list = []
    for j_node in range(n_node):
        i_node1 = i_node + j_node
        row_list = []
        data_pt = NESTGPU_GetArrayVar(ctypes.c_int(i_node1), c_var_name)
        array_size = GetNeuronVarSize(i_node1, var_name)
        for i in range(array_size):
            row_list.append(data_pt[i])
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def GetNeuronListArrayVar(node_list, var_name):
    "Get neuron array variable"
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    data_list = []
    for i_node in node_list:
        row_list = []
        data_pt = NESTGPU_GetArrayVar(ctypes.c_int(i_node), c_var_name)
        array_size = GetNeuronVarSize(i_node, var_name)
        for i in range(array_size):
            row_list.append(data_pt[i])
        data_list.append(row_list)

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def GetNeuronStatus(nodes, var_name):
    "Get neuron group scalar or array variable or parameter"
    if (type(nodes) != list) & (type(nodes) != tuple) & (type(nodes) != NodeSeq):
        raise ValueError("Unknown node type")
    c_var_name = ctypes.create_string_buffer(to_byte_str(var_name), len(var_name) + 1)
    if type(nodes) == NodeSeq:
        if IsNeuronScalParam(nodes.i0, var_name) | IsNeuronPortParam(
            nodes.i0, var_name
        ):
            ret = GetNeuronParam(nodes.i0, nodes.n, var_name)
        elif IsNeuronArrayParam(nodes.i0, var_name):
            ret = GetArrayParam(nodes.i0, nodes.n, var_name)
        elif IsNeuronIntVar(nodes.i0, var_name):
            ret = GetNeuronIntVar(nodes.i0, nodes.n, var_name)
        elif IsNeuronScalVar(nodes.i0, var_name) | IsNeuronPortVar(nodes.i0, var_name):
            ret = GetNeuronVar(nodes.i0, nodes.n, var_name)
        elif IsNeuronArrayVar(nodes.i0, var_name):
            ret = GetArrayVar(nodes.i0, nodes.n, var_name)
        elif IsNeuronGroupParam(nodes.i0, var_name):
            ret = GetNeuronStatus(nodes.ToList(), var_name)

        else:
            raise ValueError("Unknown neuron variable or parameter")
    else:
        if IsNeuronScalParam(nodes[0], var_name) | IsNeuronPortParam(
            nodes[0], var_name
        ):
            ret = GetNeuronPtParam(nodes, var_name)
        elif IsNeuronArrayParam(nodes[0], var_name):
            ret = GetNeuronListArrayParam(nodes, var_name)
        elif IsNeuronIntVar(nodes[0], var_name):
            ret = GetNeuronPtIntVar(nodes, var_name)
        elif IsNeuronScalVar(nodes[0], var_name) | IsNeuronPortVar(nodes[0], var_name):
            ret = GetNeuronPtVar(nodes, var_name)
        elif IsNeuronArrayVar(nodes[0], var_name):
            ret = GetNeuronListArrayVar(nodes, var_name)
        elif IsNeuronGroupParam(nodes[0], var_name):
            ret = []
            for i_node in nodes:
                ret.append(GetNeuronGroupParam(i_node, var_name))
        else:
            raise ValueError("Unknown neuron variable or parameter")
    return ret


NESTGPU_GetNIntVar = _nestgpu.NESTGPU_GetNIntVar
NESTGPU_GetNIntVar.argtypes = (ctypes.c_int,)
NESTGPU_GetNIntVar.restype = ctypes.c_int


def GetNIntVar(i_node):
    "Get number of integer variables for a given node"
    ret = NESTGPU_GetNIntVar(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNScalVar = _nestgpu.NESTGPU_GetNScalVar
NESTGPU_GetNScalVar.argtypes = (ctypes.c_int,)
NESTGPU_GetNScalVar.restype = ctypes.c_int


def GetNScalVar(i_node):
    "Get number of scalar variables for a given node"
    ret = NESTGPU_GetNScalVar(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetIntVarNames = _nestgpu.NESTGPU_GetIntVarNames
NESTGPU_GetIntVarNames.argtypes = (ctypes.c_int,)
NESTGPU_GetIntVarNames.restype = ctypes.POINTER(c_char_p)


def GetIntVarNames(i_node):
    "Get list of scalar variable names"
    n_var = GetNIntVar(i_node)
    var_name_pp = ctypes.cast(
        NESTGPU_GetIntVarNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    var_name_list = []
    for i in range(n_var):
        var_name_p = var_name_pp[i]
        var_name = ctypes.cast(var_name_p, ctypes.c_char_p).value
        var_name_list.append(to_def_str(var_name))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return var_name_list


NESTGPU_GetScalVarNames = _nestgpu.NESTGPU_GetScalVarNames
NESTGPU_GetScalVarNames.argtypes = (ctypes.c_int,)
NESTGPU_GetScalVarNames.restype = ctypes.POINTER(c_char_p)


def GetScalVarNames(i_node):
    "Get list of scalar variable names"
    n_var = GetNScalVar(i_node)
    var_name_pp = ctypes.cast(
        NESTGPU_GetScalVarNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    var_name_list = []
    for i in range(n_var):
        var_name_p = var_name_pp[i]
        var_name = ctypes.cast(var_name_p, ctypes.c_char_p).value
        var_name_list.append(to_def_str(var_name))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return var_name_list


NESTGPU_GetNPortVar = _nestgpu.NESTGPU_GetNPortVar
NESTGPU_GetNPortVar.argtypes = (ctypes.c_int,)
NESTGPU_GetNPortVar.restype = ctypes.c_int


def GetNPortVar(i_node):
    "Get number of scalar variables for a given node"
    ret = NESTGPU_GetNPortVar(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetPortVarNames = _nestgpu.NESTGPU_GetPortVarNames
NESTGPU_GetPortVarNames.argtypes = (ctypes.c_int,)
NESTGPU_GetPortVarNames.restype = ctypes.POINTER(c_char_p)


def GetPortVarNames(i_node):
    "Get list of scalar variable names"
    n_var = GetNPortVar(i_node)
    var_name_pp = ctypes.cast(
        NESTGPU_GetPortVarNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    var_name_list = []
    for i in range(n_var):
        var_name_p = var_name_pp[i]
        var_name = ctypes.cast(var_name_p, ctypes.c_char_p).value
        var_name_list.append(to_def_str(var_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return var_name_list


NESTGPU_GetNScalParam = _nestgpu.NESTGPU_GetNScalParam
NESTGPU_GetNScalParam.argtypes = (ctypes.c_int,)
NESTGPU_GetNScalParam.restype = ctypes.c_int


def GetNScalParam(i_node):
    "Get number of scalar parameters for a given node"
    ret = NESTGPU_GetNScalParam(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetScalParamNames = _nestgpu.NESTGPU_GetScalParamNames
NESTGPU_GetScalParamNames.argtypes = (ctypes.c_int,)
NESTGPU_GetScalParamNames.restype = ctypes.POINTER(c_char_p)


def GetScalParamNames(i_node):
    "Get list of scalar parameter names"
    n_param = GetNScalParam(i_node)
    param_name_pp = ctypes.cast(
        NESTGPU_GetScalParamNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_GetNPortParam = _nestgpu.NESTGPU_GetNPortParam
NESTGPU_GetNPortParam.argtypes = (ctypes.c_int,)
NESTGPU_GetNPortParam.restype = ctypes.c_int


def GetNPortParam(i_node):
    "Get number of scalar parameters for a given node"
    ret = NESTGPU_GetNPortParam(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetPortParamNames = _nestgpu.NESTGPU_GetPortParamNames
NESTGPU_GetPortParamNames.argtypes = (ctypes.c_int,)
NESTGPU_GetPortParamNames.restype = ctypes.POINTER(c_char_p)


def GetPortParamNames(i_node):
    "Get list of scalar parameter names"
    n_param = GetNPortParam(i_node)
    param_name_pp = ctypes.cast(
        NESTGPU_GetPortParamNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_GetNArrayParam = _nestgpu.NESTGPU_GetNArrayParam
NESTGPU_GetNArrayParam.argtypes = (ctypes.c_int,)
NESTGPU_GetNArrayParam.restype = ctypes.c_int


def GetNArrayParam(i_node):
    "Get number of scalar parameters for a given node"
    ret = NESTGPU_GetNArrayParam(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetArrayParamNames = _nestgpu.NESTGPU_GetArrayParamNames
NESTGPU_GetArrayParamNames.argtypes = (ctypes.c_int,)
NESTGPU_GetArrayParamNames.restype = ctypes.POINTER(c_char_p)


def GetArrayParamNames(i_node):
    "Get list of scalar parameter names"
    n_param = GetNArrayParam(i_node)
    param_name_pp = ctypes.cast(
        NESTGPU_GetArrayParamNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_GetNGroupParam = _nestgpu.NESTGPU_GetNGroupParam
NESTGPU_GetNGroupParam.argtypes = (ctypes.c_int,)
NESTGPU_GetNGroupParam.restype = ctypes.c_int


def GetNGroupParam(i_node):
    "Get number of scalar parameters for a given node"
    ret = NESTGPU_GetNGroupParam(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetGroupParamNames = _nestgpu.NESTGPU_GetGroupParamNames
NESTGPU_GetGroupParamNames.argtypes = (ctypes.c_int,)
NESTGPU_GetGroupParamNames.restype = ctypes.POINTER(c_char_p)


def GetGroupParamNames(i_node):
    "Get list of scalar parameter names"
    n_param = GetNGroupParam(i_node)
    param_name_pp = ctypes.cast(
        NESTGPU_GetGroupParamNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_GetNArrayVar = _nestgpu.NESTGPU_GetNArrayVar
NESTGPU_GetNArrayVar.argtypes = (ctypes.c_int,)
NESTGPU_GetNArrayVar.restype = ctypes.c_int


def GetNArrayVar(i_node):
    "Get number of scalar variables for a given node"
    ret = NESTGPU_GetNArrayVar(ctypes.c_int(i_node))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetArrayVarNames = _nestgpu.NESTGPU_GetArrayVarNames
NESTGPU_GetArrayVarNames.argtypes = (ctypes.c_int,)
NESTGPU_GetArrayVarNames.restype = ctypes.POINTER(c_char_p)


def GetArrayVarNames(i_node):
    "Get list of scalar variable names"
    n_var = GetNArrayVar(i_node)
    var_name_pp = ctypes.cast(
        NESTGPU_GetArrayVarNames(ctypes.c_int(i_node)), ctypes.POINTER(c_char_p)
    )
    var_name_list = []
    for i in range(n_var):
        var_name_p = var_name_pp[i]
        var_name = ctypes.cast(var_name_p, ctypes.c_char_p).value
        var_name_list.append(to_def_str(var_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return var_name_list


def SetNeuronStatus(nodes, var_name, val):
    "Set neuron group scalar or array variable or parameter"
    if (type(nodes) != list) & (type(nodes) != tuple) & (type(nodes) != NodeSeq):
        raise ValueError("Unknown node type")
    if type(val) == dict:
        if (
            (
                type(nodes) == NodeSeq
                and (
                    IsNeuronScalParam(nodes.i0, var_name)
                    or IsNeuronScalVar(nodes.i0, var_name)
                    or IsNeuronPortParam(nodes.i0, var_name)
                    or IsNeuronPortVar(nodes.i0, var_name)
                )
            )
            or IsNeuronScalParam(nodes[0], var_name)
            or IsNeuronScalVar(nodes[0], var_name)
            or IsNeuronPortParam(nodes[0], var_name)
            or IsNeuronPortVar(nodes[0], var_name)
        ):
            for dict_param_name in val:
                pval = val[dict_param_name]
                if dict_param_name == "array":
                    arr = (ctypes.c_float * len(pval))(*pval)
                    array_pt = ctypes.cast(arr, ctypes.c_void_p)
                    SetDistributionFloatPtParam("array_pt", array_pt)
                    distr_idx = distribution_dict["array"]
                    SetDistributionIntParam("distr_idx", distr_idx)
                elif dict_param_name == "distribution":
                    distr_idx = distribution_dict[pval]
                    SetDistributionIntParam("distr_idx", distr_idx)
                else:
                    if IsDistributionFloatParam(dict_param_name):
                        if (
                            (
                                type(nodes) == NodeSeq
                                and (
                                    IsNeuronScalParam(nodes.i0, var_name)
                                    or IsNeuronScalVar(nodes.i0, var_name)
                                )
                            )
                            or IsNeuronScalParam(nodes[0], var_name)
                            or IsNeuronScalVar(nodes[0], var_name)
                        ):
                            SetDistributionIntParam("vect_size", 1)
                            SetDistributionScalParam(dict_param_name, pval)
                        elif (
                            (
                                type(nodes) == NodeSeq
                                and (
                                    IsNeuronPortParam(nodes.i0, var_name)
                                    or IsNeuronPortVar(nodes.i0, var_name)
                                )
                            )
                            or IsNeuronPortParam(nodes[0], var_name)
                            or IsNeuronPortVar(nodes[0], var_name)
                        ):
                            SetDistributionIntParam("vect_size", len(pval))
                            for i, value in enumerate(pval):
                                SetDistributionVectParam(dict_param_name, value, i)
                    else:
                        print("Parameter name: ", dict_param_name)
                        raise ValueError("Unknown distribution parameter")
            # set values from array or from distribution
            if type(nodes) == NodeSeq:
                if IsNeuronScalParam(nodes.i0, var_name):
                    SetNeuronScalParamDistr(nodes.i0, nodes.n, var_name)
                elif IsNeuronScalVar(nodes.i0, var_name):
                    SetNeuronScalVarDistr(nodes.i0, nodes.n, var_name)
                elif IsNeuronPortParam(nodes.i0, var_name):
                    SetNeuronPortParamDistr(nodes.i0, nodes.n, var_name)
                elif IsNeuronPortVar(nodes.i0, var_name):
                    SetNeuronPortVarDistr(nodes.i0, nodes.n, var_name)
                else:
                    raise ValueError("Unknown neuron variable or parameter")

            else:
                if IsNeuronScalParam(nodes[0], var_name):
                    SetNeuronPtScalParamDistr(nodes, var_name)
                elif IsNeuronScalVar(nodes[0], var_name):
                    SetNeuronPtScalVarDistr(nodes, var_name)
                elif IsNeuronPortParam(nodes[0], var_name):
                    SetNeuronPtPortParamDistr(nodes, var_name)
                elif IsNeuronPortVar(nodes[0], var_name):
                    SetNeuronPtPortVarDistr(nodes, var_name)
                else:
                    raise ValueError("Unknown neuron variable or parameter")

        else:
            print("Parameter or variable ", var_name)
            raise ValueError("cannot be initialized by arrays or distributions")

    elif type(nodes) == NodeSeq:
        if IsNeuronGroupParam(nodes.i0, var_name):
            SetNeuronGroupParam(nodes, var_name, val)
        elif IsNeuronScalParam(nodes.i0, var_name):
            SetNeuronScalParam(nodes.i0, nodes.n, var_name, val)
        elif IsNeuronPortParam(nodes.i0, var_name) | IsNeuronArrayParam(
            nodes.i0, var_name
        ):
            SetNeuronArrayParam(nodes.i0, nodes.n, var_name, val)
        elif IsNeuronIntVar(nodes.i0, var_name):
            SetNeuronIntVar(nodes.i0, nodes.n, var_name, val)
        elif IsNeuronScalVar(nodes.i0, var_name):
            SetNeuronScalVar(nodes.i0, nodes.n, var_name, val)
        elif IsNeuronPortVar(nodes.i0, var_name) | IsNeuronArrayVar(nodes.i0, var_name):
            SetNeuronArrayVar(nodes.i0, nodes.n, var_name, val)
        else:
            raise ValueError("Unknown neuron variable or parameter")
    else:
        if IsNeuronScalParam(nodes[0], var_name):
            SetNeuronPtScalParam(nodes, var_name, val)
        elif IsNeuronPortParam(nodes[0], var_name) | IsNeuronArrayParam(
            nodes[0], var_name
        ):
            SetNeuronPtArrayParam(nodes, var_name, val)
        elif IsNeuronIntVar(nodes[0], var_name):
            SetNeuronPtIntVar(nodes, var_name, val)
        elif IsNeuronScalVar(nodes[0], var_name):
            SetNeuronPtScalVar(nodes, var_name, val)
        elif IsNeuronPortVar(nodes[0], var_name) | IsNeuronArrayVar(nodes[0], var_name):
            SetNeuronPtArrayVar(nodes, var_name, val)
        else:
            raise ValueError("Unknown neuron variable or parameter")


#############################################################
def SetConnectionStatus(conn, param_name, val):
    "Set connection integer or float parameter"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "SetConnectionStatus argument 1 type must be "
            "ConnectionList, int, list or tuple"
        )
    if (not IsConnectionFloatParam(param_name)) and (
        not IsConnectionIntParam(param_name)
    ):
        raise ValueError("Unknown connection parameter in SetConnectionStatus")

    if type(val) == dict:
        gc.disable()
        for dict_param_name in val:
            pval = val[dict_param_name]
            if dict_param_name == "array":
                distr_idx = distribution_dict["array"]
                SetDistributionIntParam("distr_idx", distr_idx)
                SetDistributionIntParam("vect_size", 1)
                if IsConnectionFloatParam(param_name):
                    arr = (ctypes.c_float * len(pval))(*pval)
                else:
                    arr = (ctypes.c_int * len(pval))(*pval)
                array_pt = ctypes.cast(arr, ctypes.c_void_p)
                SetDistributionFloatPtParam("array_pt", array_pt)
            elif dict_param_name == "distribution":
                if not IsConnectionFloatParam(param_name):
                    raise ValueError(
                        "Only float connection parameters can be"
                        " assigned using distributions"
                    )
                distr_idx = distribution_dict[pval]
                SetDistributionIntParam("distr_idx", distr_idx)
                SetDistributionIntParam("vect_size", 1)
            elif IsDistributionFloatParam(dict_param_name):
                SetDistributionScalParam(dict_param_name, pval)
            else:
                print("Parameter name: ", dict_param_name)
                raise ValueError("Unknown distribution parameter")
        # set values from array or from distribution
        if IsConnectionFloatParam(param_name):
            SetConnectionFloatParamDistr(conn, param_name)
        else:
            SetConnectionIntParamArr(conn, param_name, arr)
        gc.enable()
    elif IsConnectionFloatParam(param_name):
        SetConnectionFloatParam(conn, param_name, val)
    else:
        SetConnectionIntParam(conn, param_name, val)


######################################################################

NESTGPU_Calibrate = _nestgpu.NESTGPU_Calibrate
NESTGPU_Calibrate.restype = ctypes.c_int


def Calibrate():
    "Calibrate simulation"
    ret = NESTGPU_Calibrate()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_Simulate = _nestgpu.NESTGPU_Simulate
NESTGPU_Simulate.restype = ctypes.c_int


def Simulate(sim_time=1000.0):
    "Simulate neural activity"
    SetSimTime(sim_time)
    ret = NESTGPU_Simulate()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_ConnectMpiInit = _nestgpu.NESTGPU_ConnectMpiInit
NESTGPU_ConnectMpiInit.argtypes = (
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p),
)
NESTGPU_ConnectMpiInit.restype = ctypes.c_int


def ConnectMpiInit():
    "Initialize MPI connectivity"
    argc = len(sys.argv)
    c_argc = ctypes.c_int(argc)
    c_argv = (ctypes.c_char_p * (argc + 1))()
    for i, arg in enumerate(sys.argv):
        c_argv[i] = arg.encode("utf-8", "strict") + b"\0"
    c_argv[argc] = None
    ret = NESTGPU_ConnectMpiInit(c_argc, c_argv)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_FakeConnectMpiInit = _nestgpu.NESTGPU_FakeConnectMpiInit
NESTGPU_FakeConnectMpiInit.argtypes = (ctypes.c_int, ctypes.c_int)
NESTGPU_FakeConnectMpiInit.restype = ctypes.c_int


def FakeConnectMpiInit(n_hosts, this_host):
    "Initialize fake MPI connectivity"
    ret = NESTGPU_FakeConnectMpiInit(ctypes.c_int(n_hosts), ctypes.c_int(this_host))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNHosts = _nestgpu.NESTGPU_SetNHosts
NESTGPU_SetNHosts.argtypes = (ctypes.c_int,)
NESTGPU_SetNHosts.restype = ctypes.c_int


def SetNHosts(n_hosts):
    "Set number of hosts when it should differ from number of MPI processes"
    ret = NESTGPU_SetNHosts(ctypes.c_int(n_hosts))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_HostId = _nestgpu.NESTGPU_HostId
NESTGPU_HostId.restype = ctypes.c_int


def HostId():
    "Get host Id"
    ret = NESTGPU_HostId()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_HostNum = _nestgpu.NESTGPU_HostNum
NESTGPU_HostNum.restype = ctypes.c_int


def HostNum():
    "Get number of hosts"
    ret = NESTGPU_HostNum()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_getCUDAMemHostUsed = _nestgpu.NESTGPU_getCUDAMemHostUsed
NESTGPU_getCUDAMemHostUsed.restype = ctypes.c_size_t


def getCUDAMemHostUsed():
    "Get CUDA memory currently used by this host"
    ret = NESTGPU_getCUDAMemHostUsed()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_getCUDAMemHostPeak = _nestgpu.NESTGPU_getCUDAMemHostPeak
NESTGPU_getCUDAMemHostPeak.restype = ctypes.c_size_t


def getCUDAMemHostPeak():
    "Get maximum CUDA memory used by this host"
    ret = NESTGPU_getCUDAMemHostPeak()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_getCUDAMemTotal = _nestgpu.NESTGPU_getCUDAMemTotal
NESTGPU_getCUDAMemTotal.restype = ctypes.c_size_t


def getCUDAMemTotal():
    "Get total CUDA memory"
    ret = NESTGPU_getCUDAMemTotal()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_getCUDAMemFree = _nestgpu.NESTGPU_getCUDAMemFree
NESTGPU_getCUDAMemFree.restype = ctypes.c_size_t


def getCUDAMemFree():
    "Get free CUDA memory"
    ret = NESTGPU_getCUDAMemFree()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_MpiFinalize = _nestgpu.NESTGPU_MpiFinalize
NESTGPU_MpiFinalize.restype = ctypes.c_int


def MpiFinalize():
    "Finalize MPI"
    ret = NESTGPU_MpiFinalize()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_RandomInt = _nestgpu.NESTGPU_RandomInt
NESTGPU_RandomInt.argtypes = (ctypes.c_size_t,)
NESTGPU_RandomInt.restype = ctypes.POINTER(ctypes.c_uint)


def RandomInt(n):
    "Generate n random integers in CUDA memory"
    ret = NESTGPU_RandomInt(ctypes.c_size_t(n))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_RandomUniform = _nestgpu.NESTGPU_RandomUniform
NESTGPU_RandomUniform.argtypes = (ctypes.c_size_t,)
NESTGPU_RandomUniform.restype = c_float_p


def RandomUniform(n):
    "Generate n random floats with uniform distribution in (0,1) in CUDA memory"
    ret = NESTGPU_RandomUniform(ctypes.c_size_t(n))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_RandomNormal = _nestgpu.NESTGPU_RandomNormal
NESTGPU_RandomNormal.argtypes = (ctypes.c_size_t, ctypes.c_float, ctypes.c_float)
NESTGPU_RandomNormal.restype = c_float_p


def RandomNormal(n, mean, stddev):
    "Generate n random floats with normal distribution in CUDA memory"
    ret = NESTGPU_RandomNormal(
        ctypes.c_size_t(n), ctypes.c_float(mean), ctypes.c_float(stddev)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_RandomLognormalClipped = _nestgpu.NESTGPU_RandomLognormalClipped
NESTGPU_RandomLognormalClipped.argtypes = (
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
)
NESTGPU_RandomLognormalClipped.restype = c_float_p


def RandomLognormalClipped(n, mean, stddev, vmin, vmax, vstep):
    "Generate n random floats with lognormal distribution in CUDA memory"
    ret = NESTGPU_RandomLognormalClipped(
        ctypes.c_size_t(n),
        ctypes.c_float(mean),
        ctypes.c_float(stddev),
        ctypes.c_float(vmin),
        ctypes.c_float(vmax),
        ctypes.c_float(vstep),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_RandomNormalClipped = _nestgpu.NESTGPU_RandomNormalClipped
NESTGPU_RandomNormalClipped.argtypes = (
    ctypes.c_size_t,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
    ctypes.c_float,
)
NESTGPU_RandomNormalClipped.restype = c_float_p


def RandomNormalClipped(n, mean, stddev, vmin, vmax, vstep=0):
    "Generate n random floats with normal clipped distribution in CUDA memory"
    ret = NESTGPU_RandomNormalClipped(
        ctypes.c_size_t(n),
        ctypes.c_float(mean),
        ctypes.c_float(stddev),
        ctypes.c_float(vmin),
        ctypes.c_float(vmax),
        ctypes.c_float(vstep),
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_ConnSpecInit = _nestgpu.NESTGPU_ConnSpecInit
NESTGPU_ConnSpecInit.restype = ctypes.c_int


def ConnSpecInit():
    "Initialize connection rules specification"
    ret = NESTGPU_ConnSpecInit()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetConnSpecParam = _nestgpu.NESTGPU_SetConnSpecParam
NESTGPU_SetConnSpecParam.argtypes = (c_char_p, ctypes.c_int)
NESTGPU_SetConnSpecParam.restype = ctypes.c_int


def SetConnSpecParam(param_name, val):
    "Set connection parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetConnSpecParam(c_param_name, ctypes.c_int(val))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_ConnSpecIsParam = _nestgpu.NESTGPU_ConnSpecIsParam
NESTGPU_ConnSpecIsParam.argtypes = (c_char_p,)
NESTGPU_ConnSpecIsParam.restype = ctypes.c_int


def ConnSpecIsParam(param_name):
    "Check name of connection parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_ConnSpecIsParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SynSpecInit = _nestgpu.NESTGPU_SynSpecInit
NESTGPU_SynSpecInit.restype = ctypes.c_int


def SynSpecInit():
    "Initializa synapse specification"
    ret = NESTGPU_SynSpecInit()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetSynSpecIntParam = _nestgpu.NESTGPU_SetSynSpecIntParam
NESTGPU_SetSynSpecIntParam.argtypes = (c_char_p, ctypes.c_int)
NESTGPU_SetSynSpecIntParam.restype = ctypes.c_int


def SetSynSpecIntParam(param_name, val):
    "Set synapse int parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetSynSpecIntParam(c_param_name, ctypes.c_int(val))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetSynSpecFloatParam = _nestgpu.NESTGPU_SetSynSpecFloatParam
NESTGPU_SetSynSpecFloatParam.argtypes = (c_char_p, ctypes.c_float)
NESTGPU_SetSynSpecFloatParam.restype = ctypes.c_int


def SetSynSpecFloatParam(param_name, val):
    "Set synapse float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetSynSpecFloatParam(c_param_name, ctypes.c_float(val))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetSynSpecFloatPtParam = _nestgpu.NESTGPU_SetSynSpecFloatPtParam
NESTGPU_SetSynSpecFloatPtParam.argtypes = (c_char_p, ctypes.c_void_p)
NESTGPU_SetSynSpecFloatPtParam.restype = ctypes.c_int


def SetSynSpecFloatPtParam(param_name, arr):
    "Set synapse pointer to float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    if (type(arr) is list) | (type(arr) is tuple):
        arr = (ctypes.c_float * len(arr))(*arr)
    arr_pt = ctypes.cast(arr, ctypes.c_void_p)
    ret = NESTGPU_SetSynSpecFloatPtParam(c_param_name, arr_pt)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SynSpecIsIntParam = _nestgpu.NESTGPU_SynSpecIsIntParam
NESTGPU_SynSpecIsIntParam.argtypes = (c_char_p,)
NESTGPU_SynSpecIsIntParam.restype = ctypes.c_int


def SynSpecIsIntParam(param_name):
    "Check name of synapse int parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SynSpecIsIntParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SynSpecIsFloatParam = _nestgpu.NESTGPU_SynSpecIsFloatParam
NESTGPU_SynSpecIsFloatParam.argtypes = (c_char_p,)
NESTGPU_SynSpecIsFloatParam.restype = ctypes.c_int


def SynSpecIsFloatParam(param_name):
    "Check name of synapse float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SynSpecIsFloatParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SynSpecIsFloatPtParam = _nestgpu.NESTGPU_SynSpecIsFloatPtParam
NESTGPU_SynSpecIsFloatPtParam.argtypes = (c_char_p,)
NESTGPU_SynSpecIsFloatPtParam.restype = ctypes.c_int


def SynSpecIsFloatPtParam(param_name):
    "Check name of synapse pointer to float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SynSpecIsFloatPtParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def DictToArray(param_dict, array_size):
    dist_name = None
    arr = None
    low = -1.0e35
    high = 1.0e35
    mu = None
    sigma = None
    vstep = 0

    for param_name in param_dict:
        pval = param_dict[param_name]
        if param_name == "array":
            dist_name = "array"
            arr = pval
        elif param_name == "distribution":
            dist_name = pval
        elif param_name == "low":
            low = pval
        elif param_name == "high":
            high = pval
        elif param_name == "mu":
            mu = pval
        elif param_name == "sigma":
            sigma = pval
        elif param_name == "step":
            vstep = pval
        else:
            raise ValueError("Unknown parameter name in dictionary")

    if dist_name == "array":
        if (type(arr) is list) | (type(arr) is tuple):
            if len(arr) != array_size:
                raise ValueError("Wrong array size.")
            arr = (ctypes.c_float * len(arr))(*arr)
            # array_pt = ctypes.cast(arr, ctypes.c_void_p)
            # return array_pt
        return arr
    elif dist_name == "normal":
        return RandomNormal(array_size, mu, sigma)
    elif dist_name == "normal_clipped":
        return RandomNormalClipped(array_size, mu, sigma, low, high, vstep)
    elif dist_name == "lognormal_clipped":
        return RandomLognormalClipped(array_size, mu, sigma, low, high, vstep)
    else:
        raise ValueError("Unknown distribution")


def RuleArraySize(conn_dict, source, target):
    if conn_dict["rule"] == "one_to_one":
        array_size = len(source)
    elif conn_dict["rule"] == "all_to_all":
        array_size = len(source) * len(target)
    elif conn_dict["rule"] == "fixed_total_number":
        array_size = conn_dict["total_num"]
    elif conn_dict["rule"] == "fixed_indegree":
        array_size = len(target) * conn_dict["indegree"]
    elif conn_dict["rule"] == "fixed_outdegree":
        array_size = len(source) * conn_dict["outdegree"]
    else:
        raise ValueError("Unknown number of connections for this rule")
    return array_size


def SetSynParamFromArray(param_name, par_dict, array_size):
    arr_param_name = param_name + "_array"
    if not SynSpecIsFloatPtParam(arr_param_name):
        raise ValueError("Synapse parameter cannot be set by arrays or distributions")
    arr = DictToArray(par_dict, array_size)

    array_pt = ctypes.cast(arr, ctypes.c_void_p)
    SetSynSpecFloatPtParam(arr_param_name, array_pt)


NESTGPU_ConnectSeqSeq = _nestgpu.NESTGPU_ConnectSeqSeq
NESTGPU_ConnectSeqSeq.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
)
NESTGPU_ConnectSeqSeq.restype = ctypes.c_int

NESTGPU_ConnectSeqGroup = _nestgpu.NESTGPU_ConnectSeqGroup
NESTGPU_ConnectSeqGroup.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
)
NESTGPU_ConnectSeqGroup.restype = ctypes.c_int

NESTGPU_ConnectGroupSeq = _nestgpu.NESTGPU_ConnectGroupSeq
NESTGPU_ConnectGroupSeq.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
)
NESTGPU_ConnectGroupSeq.restype = ctypes.c_int

NESTGPU_ConnectGroupGroup = _nestgpu.NESTGPU_ConnectGroupGroup
NESTGPU_ConnectGroupGroup.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
)
NESTGPU_ConnectGroupGroup.restype = ctypes.c_int


def Connect(source, target, conn_dict, syn_dict):
    "Connect two node groups"
    if (type(source) != list) & (type(source) != tuple) & (type(source) != NodeSeq):
        raise ValueError("Unknown source type")
    if (type(target) != list) & (type(target) != tuple) & (type(target) != NodeSeq):
        raise ValueError("Unknown target type")

    gc.disable()  # temporarily disable garbage collection
    ConnSpecInit()
    SynSpecInit()
    for param_name in conn_dict:
        if param_name == "rule":
            for i_rule in range(len(conn_rule_name)):
                if conn_dict[param_name] == conn_rule_name[i_rule]:
                    break
            if i_rule < len(conn_rule_name):
                SetConnSpecParam(param_name, i_rule)
            else:
                raise ValueError("Unknown connection rule")
        elif ConnSpecIsParam(param_name):
            SetConnSpecParam(param_name, conn_dict[param_name])
        else:
            raise ValueError("Unknown connection parameter")

    array_size = RuleArraySize(conn_dict, source, target)

    for param_name in syn_dict:
        if SynSpecIsIntParam(param_name):
            val = syn_dict[param_name]
            if (param_name == "synapse_group") & (type(val) == SynGroup):
                val = val.i_syn_group
            SetSynSpecIntParam(param_name, val)
        elif SynSpecIsFloatParam(param_name):
            fpar = syn_dict[param_name]
            if type(fpar) == dict:
                for dict_param_name in fpar:
                    pval = fpar[dict_param_name]
                    if dict_param_name == "array":
                        arr = pval
                        arr_param_name = param_name + "_array"
                        if not SynSpecIsFloatPtParam(arr_param_name):
                            raise ValueError(
                                "Synapse parameter cannot be set by arrays"
                            )
                        array_pt = ctypes.cast(arr, ctypes.c_void_p)
                        SetSynSpecFloatPtParam(arr_param_name, array_pt)
                    elif dict_param_name == "distribution":
                        distr_idx = distribution_dict[pval]
                        distr_param_name = param_name + "_distribution"
                        if not SynSpecIsIntParam(distr_param_name):
                            raise ValueError(
                                "Synapse parameter cannot be set by distributions"
                            )
                        SetSynSpecIntParam(distr_param_name, distr_idx)
                    else:
                        param_name2 = param_name + "_" + dict_param_name
                        if SynSpecIsFloatParam(param_name2):
                            SetSynSpecFloatParam(param_name2, pval)
                        else:
                            print(param_name2)
                            raise ValueError("Unknown distribution parameter")

                # SetSynParamFromArray(param_name, fpar, array_size)
            else:
                SetSynSpecFloatParam(param_name, fpar)

        elif SynSpecIsFloatPtParam(param_name):
            SetSynSpecFloatPtParam(param_name, syn_dict[param_name])
        else:
            raise ValueError("Unknown synapse parameter")
    if (type(source) == NodeSeq) & (type(target) == NodeSeq):
        ret = NESTGPU_ConnectSeqSeq(source.i0, source.n, target.i0, target.n)
    else:
        if type(source) != NodeSeq:
            source_arr = (ctypes.c_int * len(source))(*source)
            source_arr_pt = ctypes.cast(source_arr, ctypes.c_void_p)
        if type(target) != NodeSeq:
            target_arr = (ctypes.c_int * len(target))(*target)
            target_arr_pt = ctypes.cast(target_arr, ctypes.c_void_p)
        if (type(source) == NodeSeq) & (type(target) != NodeSeq):
            ret = NESTGPU_ConnectSeqGroup(
                source.i0, source.n, target_arr_pt, len(target)
            )
        elif (type(source) != NodeSeq) & (type(target) == NodeSeq):
            ret = NESTGPU_ConnectGroupSeq(
                source_arr_pt, len(source), target.i0, target.n
            )
        else:
            ret = NESTGPU_ConnectGroupGroup(
                source_arr_pt, len(source), target_arr_pt, len(target)
            )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    gc.enable()
    return ret


NESTGPU_RemoteConnectSeqSeq = _nestgpu.NESTGPU_RemoteConnectSeqSeq
NESTGPU_RemoteConnectSeqSeq.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
)
NESTGPU_RemoteConnectSeqSeq.restype = ctypes.c_int

NESTGPU_RemoteConnectSeqGroup = _nestgpu.NESTGPU_RemoteConnectSeqGroup
NESTGPU_RemoteConnectSeqGroup.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)
NESTGPU_RemoteConnectSeqGroup.restype = ctypes.c_int

NESTGPU_RemoteConnectGroupSeq = _nestgpu.NESTGPU_RemoteConnectGroupSeq
NESTGPU_RemoteConnectGroupSeq.argtypes = (
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
)
NESTGPU_RemoteConnectGroupSeq.restype = ctypes.c_int

NESTGPU_RemoteConnectGroupGroup = _nestgpu.NESTGPU_RemoteConnectGroupGroup
NESTGPU_RemoteConnectGroupGroup.argtypes = (
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)
NESTGPU_RemoteConnectGroupGroup.restype = ctypes.c_int


def RemoteConnect(
    i_source_host, source, i_target_host, target, conn_dict, syn_dict, host_group=-1
):
    "Connect two node groups of differen mpi hosts"
    if (type(i_source_host) != int) | (type(i_target_host) != int):
        raise ValueError("Error in host index")
    if (type(source) != list) & (type(source) != tuple) & (type(source) != NodeSeq):
        raise ValueError("Unknown source type")
    if (type(target) != list) & (type(target) != tuple) & (type(target) != NodeSeq):
        raise ValueError("Unknown target type")

    ConnSpecInit()
    SynSpecInit()
    for param_name in conn_dict:
        if param_name == "rule":
            for i_rule in range(len(conn_rule_name)):
                if conn_dict[param_name] == conn_rule_name[i_rule]:
                    break
            if i_rule < len(conn_rule_name):
                SetConnSpecParam(param_name, i_rule)
            else:
                raise ValueError("Unknown connection rule")

        elif ConnSpecIsParam(param_name):
            SetConnSpecParam(param_name, conn_dict[param_name])
        else:
            raise ValueError("Unknown connection parameter")

    array_size = RuleArraySize(conn_dict, source, target)

    for param_name in syn_dict:
        if SynSpecIsIntParam(param_name):
            SetSynSpecIntParam(param_name, syn_dict[param_name])
        elif SynSpecIsFloatParam(param_name):
            fpar = syn_dict[param_name]
            if type(fpar) == dict:
                SetSynParamFromArray(param_name, fpar, array_size)
            else:
                SetSynSpecFloatParam(param_name, fpar)

        elif SynSpecIsFloatPtParam(param_name):
            SetSynSpecFloatPtParam(param_name, syn_dict[param_name])
        else:
            raise ValueError("Unknown synapse parameter")
    if (type(source) == NodeSeq) & (type(target) == NodeSeq):
        ret = NESTGPU_RemoteConnectSeqSeq(
            i_source_host,
            source.i0,
            source.n,
            i_target_host,
            target.i0,
            target.n,
            host_group,
        )

    else:
        if type(source) != NodeSeq:
            source_arr = (ctypes.c_int * len(source))(*source)
            source_arr_pt = ctypes.cast(source_arr, ctypes.c_void_p)
        if type(target) != NodeSeq:
            target_arr = (ctypes.c_int * len(target))(*target)
            target_arr_pt = ctypes.cast(target_arr, ctypes.c_void_p)
        if (type(source) == NodeSeq) & (type(target) != NodeSeq):
            ret = NESTGPU_RemoteConnectSeqGroup(
                i_source_host,
                source.i0,
                source.n,
                i_target_host,
                target_arr_pt,
                len(target),
                host_group,
            )
        elif (type(source) != NodeSeq) & (type(target) == NodeSeq):
            ret = NESTGPU_RemoteConnectGroupSeq(
                i_source_host,
                source_arr_pt,
                len(source),
                i_target_host,
                target.i0,
                target.n,
                host_group,
            )
        else:
            ret = NESTGPU_RemoteConnectGroupGroup(
                i_source_host,
                source_arr_pt,
                len(source),
                i_target_host,
                target_arr_pt,
                len(target),
                host_group,
            )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_CreateHostGroup = _nestgpu.NESTGPU_CreateHostGroup
NESTGPU_CreateHostGroup.argtypes = (c_int_p, ctypes.c_int)
NESTGPU_CreateHostGroup.restype = ctypes.c_int


def CreateHostGroup(host_list):
    "Create group of hosts and MPI communicator from list of host indexes"
    n_hosts = len(host_list)
    host_arr = (ctypes.c_int * n_hosts)(*host_list)
    host_pt = ctypes.cast(host_arr, c_int_p)
    ret = NESTGPU_CreateHostGroup(host_pt, n_hosts)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def SetStatus(gen_object, params, val=None):
    "Set neuron, connections or synapse group parameters or variables"
    " using dictionaries"

    if (
        (type(gen_object) != list)
        and (type(gen_object) != tuple)
        and (type(gen_object) != NodeSeq)
        and (type(gen_object) != RemoteNodeSeq)
        and (type(gen_object) != ConnectionList)
        and (type(gen_object) != SynGroup)
    ):
        raise ValueError("Unrecognized type for first argument of SetStatus")

    if type(gen_object) == RemoteNodeSeq:
        if gen_object.i_host == HostId():
            SetStatus(gen_object.node_seq, params, val)
        return

    gc.disable()
    if type(gen_object) == SynGroup:
        ret = SetSynGroupStatus(gen_object, params, val)
        gc.enable()
        return ret
    if val != None:
        if type(gen_object) == ConnectionList:
            SetConnectionStatus(gen_object, params, val)
        else:
            SetNeuronStatus(gen_object, params, val)
    elif type(params) == dict:
        for param_name in params:
            if type(gen_object) == ConnectionList:
                SetConnectionStatus(gen_object, param_name, params[param_name])
            else:
                SetNeuronStatus(gen_object, param_name, params[param_name])
    elif (type(params) == list) | (type(params) is tuple):
        if len(params) != len(gen_object):
            raise ValueError(
                "List should have the same size as the first argument of SetStatus"
            )
        for param_dict in params:
            if type(param_dict) != dict:
                raise ValueError("Type of list elements should be dict")
            for param_name in param_dict:
                if type(gen_object) == ConnectionList:
                    SetConnectionStatus(gen_object, param_name, param_dict[param_name])
                else:
                    SetNeuronStatus(gen_object, param_name, param_dict[param_name])
    else:
        raise ValueError("Wrong argument in SetStatus")
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    gc.enable()


# xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

NESTGPU_GetSeqSeqConnections = _nestgpu.NESTGPU_GetSeqSeqConnections
NESTGPU_GetSeqSeqConnections.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    c_int64_p,
)
NESTGPU_GetSeqSeqConnections.restype = c_int64_p

NESTGPU_GetSeqGroupConnections = _nestgpu.NESTGPU_GetSeqGroupConnections
NESTGPU_GetSeqGroupConnections.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    c_int64_p,
)
NESTGPU_GetSeqGroupConnections.restype = c_int64_p

NESTGPU_GetGroupSeqConnections = _nestgpu.NESTGPU_GetGroupSeqConnections
NESTGPU_GetGroupSeqConnections.argtypes = (
    c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    c_int64_p,
)
NESTGPU_GetGroupSeqConnections.restype = c_int64_p

NESTGPU_GetGroupGroupConnections = _nestgpu.NESTGPU_GetGroupGroupConnections
NESTGPU_GetGroupGroupConnections.argtypes = (
    c_void_p,
    ctypes.c_int,
    c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    c_int64_p,
)
NESTGPU_GetGroupGroupConnections.restype = c_int64_p


def GetConnections(source=None, target=None, syn_group=-1):
    "Get connections between two node groups"
    if source == None:
        source = NodeSeq(None)
    if target == None:
        target = NodeSeq(None)
    if type(source) == int:
        source = [source]
    if type(target) == int:
        target = [target]
    if (type(source) != list) & (type(source) != tuple) & (type(source) != NodeSeq):
        raise ValueError("Unknown source type")
    if (type(target) != list) & (type(target) != tuple) & (type(target) != NodeSeq):
        raise ValueError("Unknown target type")

    n_conn = ctypes.c_int64(0)
    if (type(source) == NodeSeq) & (type(target) == NodeSeq):
        conn_arr = NESTGPU_GetSeqSeqConnections(
            source.i0, source.n, target.i0, target.n, syn_group, ctypes.byref(n_conn)
        )
    else:
        if type(source) != NodeSeq:
            source_arr = (ctypes.c_int * len(source))(*source)
            source_arr_pt = ctypes.cast(source_arr, ctypes.c_void_p)
        if type(target) != NodeSeq:
            target_arr = (ctypes.c_int * len(target))(*target)
            target_arr_pt = ctypes.cast(target_arr, ctypes.c_void_p)
        if (type(source) == NodeSeq) & (type(target) != NodeSeq):
            conn_arr = NESTGPU_GetSeqGroupConnections(
                source.i0,
                source.n,
                target_arr_pt,
                len(target),
                syn_group,
                ctypes.byref(n_conn),
            )
        elif (type(source) != NodeSeq) & (type(target) == NodeSeq):
            conn_arr = NESTGPU_GetGroupSeqConnections(
                source_arr_pt,
                len(source),
                target.i0,
                target.n,
                syn_group,
                ctypes.byref(n_conn),
            )
        else:
            conn_arr = NESTGPU_GetGroupGroupConnections(
                source_arr_pt,
                len(source),
                target_arr_pt,
                len(target),
                syn_group,
                ctypes.byref(n_conn),
            )

    conn_list = []
    for i_conn in range(n_conn.value):
        conn_list.append(conn_arr[i_conn])
    ret = ConnectionList(conn_list)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetConnectionStatus = _nestgpu.NESTGPU_GetConnectionStatus
NESTGPU_GetConnectionStatus.argtypes = (
    c_int64_p,
    ctypes.c_int64,
    c_int_p,
    c_int_p,
    c_int_p,
    c_int_p,
    c_float_p,
    c_float_p,
)
NESTGPU_GetConnectionStatus.restype = ctypes.c_int


def GetConnectionStatus(conn):
    "Get all parameters of connection list conn"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "GetConnectionStatus argument type must be "
            "ConnectionList, int, list or tuple"
        )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)
    i_source = (ctypes.c_int * n_conn)()
    i_target = (ctypes.c_int * n_conn)()
    i_port = (ctypes.c_int * n_conn)()
    i_syn_group = (ctypes.c_int * n_conn)()
    delay = (ctypes.c_float * n_conn)()
    weight = (ctypes.c_float * n_conn)()

    NESTGPU_GetConnectionStatus(
        conn_arr, n_conn, i_source, i_target, i_port, i_syn_group, delay, weight
    )
    status_list = []
    for i in range(n_conn):
        status_dict = {}
        status_dict["index"] = conn_arr[i]
        status_dict["source"] = i_source[i]
        status_dict["target"] = i_target[i]
        status_dict["port"] = i_port[i]
        status_dict["syn_group"] = i_syn_group[i]
        status_dict["delay"] = delay[i]
        status_dict["weight"] = weight[i]

        status_list.append(status_dict)

    return status_list


NESTGPU_IsConnectionFloatParam = _nestgpu.NESTGPU_IsConnectionFloatParam
NESTGPU_IsConnectionFloatParam.argtypes = (c_char_p,)
NESTGPU_IsConnectionFloatParam.restype = ctypes.c_int


def IsConnectionFloatParam(param_name):
    "Check name of connection float parameter"
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsConnectionFloatParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_IsConnectionIntParam = _nestgpu.NESTGPU_IsConnectionIntParam
NESTGPU_IsConnectionIntParam.argtypes = (c_char_p,)
NESTGPU_IsConnectionIntParam.restype = ctypes.c_int


def IsConnectionIntParam(param_name):
    "Check name of connection int parameter"
    if param_name == "index":
        return 1
    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsConnectionIntParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetConnectionFloatParam = _nestgpu.NESTGPU_GetConnectionFloatParam
NESTGPU_GetConnectionFloatParam.argtypes = (
    c_int64_p,
    ctypes.c_int64,
    c_float_p,
    c_char_p,
)
NESTGPU_GetConnectionFloatParam.restype = ctypes.c_int


def GetConnectionFloatParam(conn, param_name):
    "Get the float parameter param_name from the connection list conn"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "GetConnectionFloatParam argument 1 type must be "
            "ConnectionList, int, list or tuple"
        )

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)
    param_arr = (ctypes.c_float * n_conn)()

    NESTGPU_GetConnectionFloatParam(conn_arr, n_conn, param_arr, c_param_name)
    data_list = []
    for i_conn in range(n_conn):
        data_list.append(param_arr[i_conn])

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetConnectionIntParam = _nestgpu.NESTGPU_GetConnectionIntParam
NESTGPU_GetConnectionIntParam.argtypes = (c_int64_p, ctypes.c_int64, c_int_p, c_char_p)
NESTGPU_GetConnectionIntParam.restype = ctypes.c_int


def GetConnectionIntParam(conn, param_name):
    "Get the integer parameter param_name from the connection list conn"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "GetConnectionIntParam argument 1 type must be "
            "ConnectionList, int, list or tuple"
        )

    if param_name == "index":
        return conn

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)
    param_arr = (ctypes.c_int * n_conn)()

    NESTGPU_GetConnectionIntParam(conn_arr, n_conn, param_arr, c_param_name)
    data_list = []
    for i_conn in range(n_conn):
        data_list.append(param_arr[i_conn])

    ret = data_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetConnectionFloatParamDistr = _nestgpu.NESTGPU_SetConnectionFloatParamDistr
NESTGPU_SetConnectionFloatParamDistr.argtypes = (c_int64_p, ctypes.c_int64, c_char_p)
NESTGPU_SetConnectionFloatParamDistr.restype = ctypes.c_int


def SetConnectionFloatParamDistr(conn, param_name):
    "Set the float parameter param_name of the connection list conn"
    "using values from a distribution of from an array"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "SetConnectionFloatParamDistr argument 1 type must be"
            " ConnectionList, int, list or tuple"
        )

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)

    ret = NESTGPU_SetConnectionFloatParamDistr(conn_arr, n_conn, c_param_name)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetConnectionFloatParam = _nestgpu.NESTGPU_SetConnectionFloatParam
NESTGPU_SetConnectionFloatParam.argtypes = (
    c_int64_p,
    ctypes.c_int64,
    ctypes.c_float,
    c_char_p,
)
NESTGPU_SetConnectionFloatParam.restype = ctypes.c_int


def SetConnectionFloatParam(conn, param_name, val):
    "Set the float parameter param_name of the connection list conn"
    "to the value val"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "SetConnectionFloatParam argument 1 type must be "
            "ConnectionList, int, list or tuple"
        )

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)

    ret = NESTGPU_SetConnectionFloatParam(
        conn_arr, n_conn, ctypes.c_float(val), c_param_name
    )

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetConnectionIntParamArr = _nestgpu.NESTGPU_SetConnectionIntParamArr
NESTGPU_SetConnectionIntParamArr.argtypes = (
    c_int64_p,
    ctypes.c_int64,
    c_int_p,
    c_char_p,
)
NESTGPU_SetConnectionIntParamArr.restype = ctypes.c_int


def SetConnectionIntParamArr(conn, param_name, param_arr):
    "Set the integer parameter param_name from the connection list conn"
    "using values from the array param_arr"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "SetConnectionIntParamArr argument 1 type must be "
            "ConnectionList, int, list or tuple"
        )

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)
    # c_param_arr = (ctypes.c_int * n_conn)(param_arr)

    ret = NESTGPU_SetConnectionIntParamArr(
        conn_arr, n_conn, c_int_p(param_arr), c_param_name
    )

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetConnectionIntParam = _nestgpu.NESTGPU_SetConnectionIntParam
NESTGPU_SetConnectionIntParam.argtypes = (
    c_int64_p,
    ctypes.c_int64,
    ctypes.c_int,
    c_char_p,
)
NESTGPU_SetConnectionIntParam.restype = ctypes.c_int


def SetConnectionIntParam(conn, param_name, val):
    "Set the integer parameter param_name from the connection list conn"
    "to the value val"
    if type(conn) == ConnectionList:
        conn = conn.conn_list
    elif type(conn) == int:
        conn = [conn]
    if (type(conn) != list) and (type(conn) != tuple):
        raise ValueError(
            "SetConnectionIntParam argument 1 type must be "
            "ConnectionList, int, list or tuple"
        )

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    n_conn = len(conn)
    conn_arr = (ctypes.c_int64 * n_conn)(*conn)

    ret = NESTGPU_SetConnectionIntParam(conn_arr, n_conn, val, c_param_name)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


#########################################################


def GetStatus(gen_object, var_key=None):
    "Get neuron group, connection or synapse group status"
    if type(gen_object) == SynGroup:
        return GetSynGroupStatus(gen_object, var_key)
    elif type(gen_object) == NodeSeq:
        gen_object = gen_object.ToList()
    if (type(gen_object) == list) | (type(gen_object) == tuple):
        status_list = []
        for gen_elem in gen_object:
            elem_dict = GetStatus(gen_elem, var_key)
            status_list.append(elem_dict)
        return status_list
    if (type(var_key) == list) | (type(var_key) == tuple):
        status_list = []
        for var_elem in var_key:
            var_value = GetStatus(gen_object, var_elem)
            status_list.append(var_value)
        return status_list
    elif var_key == None:
        if type(gen_object) == ConnectionList:
            status_dict = GetConnectionStatus(gen_object)
        elif type(gen_object) == int:
            i_node = gen_object
            status_dict = {}
            name_list = (
                GetIntVarNames(i_node)
                + GetScalVarNames(i_node)
                + GetScalParamNames(i_node)
                + GetPortVarNames(i_node)
                + GetPortParamNames(i_node)
                + GetArrayVarNames(i_node)
                + GetArrayParamNames(i_node)
                + GetGroupParamNames(i_node)
            )
            for var_name in name_list:
                val = GetStatus(i_node, var_name)
                status_dict[var_name] = val
        else:
            raise ValueError("Unknown object type in GetStatus")
        return status_dict
    elif (type(var_key) == str) | (type(var_key) == bytes):
        if type(gen_object) == ConnectionList:
            if IsConnectionFloatParam(var_key):
                return GetConnectionFloatParam(gen_object, var_key)
            elif IsConnectionIntParam(var_key):
                return GetConnectionIntParam(gen_object, var_key)
            else:
                raise ValueError("Unknown connection parameter in GetStatus")
        elif type(gen_object) == int:
            i_node = gen_object
            return GetNeuronStatus([i_node], var_key)[0]
        else:
            raise ValueError("Unknown object type in GetStatus")

    else:
        raise ValueError("Unknown key type in GetStatus", type(var_key))


NESTGPU_CreateSynGroup = _nestgpu.NESTGPU_CreateSynGroup
NESTGPU_CreateSynGroup.argtypes = (c_char_p,)
NESTGPU_CreateSynGroup.restype = ctypes.c_int


def CreateSynGroup(model_name, status_dict=None):
    "Create a synapse group"
    if type(status_dict) == dict:
        syn_group = CreateSynGroup(model_name)
        SetStatus(syn_group, status_dict)
        return syn_group
    elif status_dict != None:
        raise ValueError("Wrong argument in CreateSynGroup")

    c_model_name = ctypes.create_string_buffer(
        to_byte_str(model_name), len(model_name) + 1
    )
    i_syn_group = NESTGPU_CreateSynGroup(c_model_name)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return SynGroup(i_syn_group)


NESTGPU_GetSynGroupNParam = _nestgpu.NESTGPU_GetSynGroupNParam
NESTGPU_GetSynGroupNParam.argtypes = (ctypes.c_int,)
NESTGPU_GetSynGroupNParam.restype = ctypes.c_int


def GetSynGroupNParam(syn_group):
    "Get number of synapse parameters for a given synapse group"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in GetSynGroupNParam")
    i_syn_group = syn_group.i_syn_group

    ret = NESTGPU_GetSynGroupNParam(ctypes.c_int(i_syn_group))
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetSynGroupParamNames = _nestgpu.NESTGPU_GetSynGroupParamNames
NESTGPU_GetSynGroupParamNames.argtypes = (ctypes.c_int,)
NESTGPU_GetSynGroupParamNames.restype = ctypes.POINTER(c_char_p)


def GetSynGroupParamNames(syn_group):
    "Get list of synapse group parameter names"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in GetSynGroupParamNames")
    i_syn_group = syn_group.i_syn_group

    n_param = GetSynGroupNParam(syn_group)
    param_name_pp = ctypes.cast(
        NESTGPU_GetSynGroupParamNames(ctypes.c_int(i_syn_group)),
        ctypes.POINTER(c_char_p),
    )
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_IsSynGroupParam = _nestgpu.NESTGPU_IsSynGroupParam
NESTGPU_IsSynGroupParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_IsSynGroupParam.restype = ctypes.c_int


def IsSynGroupParam(syn_group, param_name):
    "Check name of synapse group parameter"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in IsSynGroupParam")
    i_syn_group = syn_group.i_syn_group

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsSynGroupParam(ctypes.c_int(i_syn_group), c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetSynGroupParam = _nestgpu.NESTGPU_GetSynGroupParam
NESTGPU_GetSynGroupParam.argtypes = (ctypes.c_int, c_char_p)
NESTGPU_GetSynGroupParam.restype = ctypes.c_float


def GetSynGroupParam(syn_group, param_name):
    "Get synapse group parameter value"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in GetSynGroupParam")
    i_syn_group = syn_group.i_syn_group

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )

    ret = NESTGPU_GetSynGroupParam(ctypes.c_int(i_syn_group), c_param_name)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetSynGroupParam = _nestgpu.NESTGPU_SetSynGroupParam
NESTGPU_SetSynGroupParam.argtypes = (ctypes.c_int, c_char_p, ctypes.c_float)
NESTGPU_SetSynGroupParam.restype = ctypes.c_int


def SetSynGroupParam(syn_group, param_name, val):
    "Set synapse group parameter value"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in SetSynGroupParam")
    i_syn_group = syn_group.i_syn_group

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetSynGroupParam(
        ctypes.c_int(i_syn_group), c_param_name, ctypes.c_float(val)
    )

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def GetSynGroupStatus(syn_group, var_key=None):
    "Get synapse group status"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in GetSynGroupStatus")
    if (type(var_key) == list) | (type(var_key) == tuple):
        status_list = []
        for var_elem in var_key:
            var_value = GetSynGroupStatus(syn_group, var_elem)
            status_list.append(var_value)
        return status_list
    elif var_key == None:
        status_dict = {}
        name_list = GetSynGroupParamNames(syn_group)
        for param_name in name_list:
            val = GetSynGroupStatus(syn_group, param_name)
            status_dict[param_name] = val
        return status_dict
    elif (type(var_key) == str) | (type(var_key) == bytes):
        return GetSynGroupParam(syn_group, var_key)
    else:
        raise ValueError("Unknown key type in GetSynGroupStatus", type(var_key))


def SetSynGroupStatus(syn_group, params, val=None):
    "Set synapse group parameters using dictionaries"
    if type(syn_group) != SynGroup:
        raise ValueError("Wrong argument type in SetSynGroupStatus")
    if (type(params) == dict) & (val == None):
        for param_name in params:
            SetSynGroupStatus(syn_group, param_name, params[param_name])
    elif type(params) == str:
        return SetSynGroupParam(syn_group, params, val)
    else:
        raise ValueError("Wrong argument in SetSynGroupStatus")
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())


NESTGPU_ActivateSpikeCount = _nestgpu.NESTGPU_ActivateSpikeCount
NESTGPU_ActivateSpikeCount.argtypes = (ctypes.c_int, ctypes.c_int)
NESTGPU_ActivateSpikeCount.restype = ctypes.c_int


def ActivateSpikeCount(nodes):
    "Activate spike count for node group"
    if type(nodes) != NodeSeq:
        raise ValueError("Argument type of ActivateSpikeCount must be NodeSeq")

    ret = NESTGPU_ActivateSpikeCount(ctypes.c_int(nodes.i0), ctypes.c_int(nodes.n))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_ActivateRecSpikeTimes = _nestgpu.NESTGPU_ActivateRecSpikeTimes
NESTGPU_ActivateRecSpikeTimes.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int)
NESTGPU_ActivateRecSpikeTimes.restype = ctypes.c_int


def ActivateRecSpikeTimes(nodes, max_n_rec_spike_times):
    "Activate spike time recording for node group"
    if type(nodes) != NodeSeq:
        raise ValueError("Argument type of ActivateRecSpikeTimes must be NodeSeq")

    ret = NESTGPU_ActivateRecSpikeTimes(
        ctypes.c_int(nodes.i0),
        ctypes.c_int(nodes.n),
        ctypes.c_int(max_n_rec_spike_times),
    )

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetRecSpikeTimesStep = _nestgpu.NESTGPU_SetRecSpikeTimesStep
NESTGPU_SetRecSpikeTimesStep.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int)
NESTGPU_SetRecSpikeTimesStep.restype = ctypes.c_int


def SetRecSpikeTimesStep(nodes, rec_spike_times_step):
    "Setp number of time steps for buffering spike time recording"
    if type(nodes) != NodeSeq:
        raise ValueError("Argument type of SetRecSpikeTimesStep must be NodeSeq")

    ret = NESTGPU_SetRecSpikeTimesStep(
        ctypes.c_int(nodes.i0),
        ctypes.c_int(nodes.n),
        ctypes.c_int(rec_spike_times_step),
    )

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNRecSpikeTimes = _nestgpu.NESTGPU_GetNRecSpikeTimes
NESTGPU_GetNRecSpikeTimes.argtypes = (ctypes.c_int,)
NESTGPU_GetNRecSpikeTimes.restype = ctypes.c_int


def GetNRecSpikeTimes(i_node):
    "Get number of recorded spike times for node"

    ret = NESTGPU_GetNRecSpikeTimes(ctypes.c_int(i_node))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetRecSpikeTimes = _nestgpu.NESTGPU_GetRecSpikeTimes
NESTGPU_GetRecSpikeTimes.argtypes = (ctypes.c_int, ctypes.c_int, c_int_pp, c_float_ppp)
NESTGPU_GetRecSpikeTimes.restype = ctypes.c_int


def GetRecSpikeTimes(nodes):
    "Get recorded spike times for node group"
    if type(nodes) != NodeSeq:
        raise ValueError("First argument type of GetRecSpikeTimes must be NodeSeq")

    n_spike_times = (c_int_p * 1)()
    n_spike_times_pt = ctypes.cast(n_spike_times, c_int_pp)
    spike_times = (c_float_pp * 1)()
    spike_times_pt = ctypes.cast(spike_times, c_float_ppp)

    spike_time_list = []
    ret1 = NESTGPU_GetRecSpikeTimes(
        ctypes.c_int(nodes.i0), ctypes.c_int(nodes.n), n_spike_times_pt, spike_times_pt
    )
    for i_n in range(nodes.n):
        spike_time_list.append([])
        n_spike = n_spike_times_pt[0][i_n]
        for i_spike in range(n_spike):
            spike_time_list[i_n].append(spike_times_pt[0][i_n][i_spike])

    ret = spike_time_list

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetNeuronGroupParam = _nestgpu.NESTGPU_SetNeuronGroupParam
NESTGPU_SetNeuronGroupParam.argtypes = (
    ctypes.c_int,
    ctypes.c_int,
    c_char_p,
    ctypes.c_float,
)
NESTGPU_SetNeuronGroupParam.restype = ctypes.c_int


def SetNeuronGroupParam(nodes, param_name, val):
    "Set neuron group parameter value"
    if type(nodes) != NodeSeq:
        raise ValueError("Wrong argument type in SetNeuronGroupParam")

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetNeuronGroupParam(
        ctypes.c_int(nodes.i0), ctypes.c_int(nodes.n), c_param_name, ctypes.c_float(val)
    )
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNBoolParam = _nestgpu.NESTGPU_GetNBoolParam
NESTGPU_GetNBoolParam.restype = ctypes.c_int


def GetNBoolParam():
    "Get number of kernel boolean parameters"

    ret = NESTGPU_GetNBoolParam()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetBoolParamNames = _nestgpu.NESTGPU_GetBoolParamNames
NESTGPU_GetBoolParamNames.restype = ctypes.POINTER(c_char_p)


def GetBoolParamNames():
    "Get list of kernel boolean parameter names"

    n_param = GetNBoolParam()
    param_name_pp = ctypes.cast(NESTGPU_GetBoolParamNames(), ctypes.POINTER(c_char_p))
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_IsBoolParam = _nestgpu.NESTGPU_IsBoolParam
NESTGPU_IsBoolParam.argtypes = (c_char_p,)
NESTGPU_IsBoolParam.restype = ctypes.c_int


def IsBoolParam(param_name):
    "Check name of kernel boolean parameter"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsBoolParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetBoolParam = _nestgpu.NESTGPU_GetBoolParam
NESTGPU_GetBoolParam.argtypes = (c_char_p,)
NESTGPU_GetBoolParam.restype = ctypes.c_bool


def GetBoolParam(param_name):
    "Get kernel boolean parameter value"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )

    ret = NESTGPU_GetBoolParam(c_param_name)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetBoolParam = _nestgpu.NESTGPU_SetBoolParam
NESTGPU_SetBoolParam.argtypes = (c_char_p, ctypes.c_bool)
NESTGPU_SetBoolParam.restype = ctypes.c_int


def SetBoolParam(param_name, val):
    "Set kernel boolean parameter value"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetBoolParam(c_param_name, ctypes.c_bool(val))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNFloatParam = _nestgpu.NESTGPU_GetNFloatParam
NESTGPU_GetNFloatParam.restype = ctypes.c_int


def GetNFloatParam():
    "Get number of kernel float parameters"

    ret = NESTGPU_GetNFloatParam()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetFloatParamNames = _nestgpu.NESTGPU_GetFloatParamNames
NESTGPU_GetFloatParamNames.restype = ctypes.POINTER(c_char_p)


def GetFloatParamNames():
    "Get list of kernel float parameter names"

    n_param = GetNFloatParam()
    param_name_pp = ctypes.cast(NESTGPU_GetFloatParamNames(), ctypes.POINTER(c_char_p))
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_IsFloatParam = _nestgpu.NESTGPU_IsFloatParam
NESTGPU_IsFloatParam.argtypes = (c_char_p,)
NESTGPU_IsFloatParam.restype = ctypes.c_int


def IsFloatParam(param_name):
    "Check name of kernel float parameter"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsFloatParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetFloatParam = _nestgpu.NESTGPU_GetFloatParam
NESTGPU_GetFloatParam.argtypes = (c_char_p,)
NESTGPU_GetFloatParam.restype = ctypes.c_float


def GetFloatParam(param_name):
    "Get kernel float parameter value"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )

    ret = NESTGPU_GetFloatParam(c_param_name)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetFloatParam = _nestgpu.NESTGPU_SetFloatParam
NESTGPU_SetFloatParam.argtypes = (c_char_p, ctypes.c_float)
NESTGPU_SetFloatParam.restype = ctypes.c_int


def SetFloatParam(param_name, val):
    "Set kernel float parameter value"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetFloatParam(c_param_name, ctypes.c_float(val))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetNIntParam = _nestgpu.NESTGPU_GetNIntParam
NESTGPU_GetNIntParam.restype = ctypes.c_int


def GetNIntParam():
    "Get number of kernel int parameters"

    ret = NESTGPU_GetNIntParam()
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetIntParamNames = _nestgpu.NESTGPU_GetIntParamNames
NESTGPU_GetIntParamNames.restype = ctypes.POINTER(c_char_p)


def GetIntParamNames():
    "Get list of kernel int parameter names"

    n_param = GetNIntParam()
    param_name_pp = ctypes.cast(NESTGPU_GetIntParamNames(), ctypes.POINTER(c_char_p))
    param_name_list = []
    for i in range(n_param):
        param_name_p = param_name_pp[i]
        param_name = ctypes.cast(param_name_p, ctypes.c_char_p).value
        param_name_list.append(to_def_str(param_name))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return param_name_list


NESTGPU_IsIntParam = _nestgpu.NESTGPU_IsIntParam
NESTGPU_IsIntParam.argtypes = (c_char_p,)
NESTGPU_IsIntParam.restype = ctypes.c_int


def IsIntParam(param_name):
    "Check name of kernel int parameter"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_IsIntParam(c_param_name) != 0
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_GetIntParam = _nestgpu.NESTGPU_GetIntParam
NESTGPU_GetIntParam.argtypes = (c_char_p,)
NESTGPU_GetIntParam.restype = ctypes.c_int


def GetIntParam(param_name):
    "Get kernel int parameter value"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )

    ret = NESTGPU_GetIntParam(c_param_name)

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_SetIntParam = _nestgpu.NESTGPU_SetIntParam
NESTGPU_SetIntParam.argtypes = (c_char_p, ctypes.c_int)
NESTGPU_SetIntParam.restype = ctypes.c_int


def SetIntParam(param_name, val):
    "Set kernel int parameter value"

    c_param_name = ctypes.create_string_buffer(
        to_byte_str(param_name), len(param_name) + 1
    )
    ret = NESTGPU_SetIntParam(c_param_name, ctypes.c_int(val))

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


def GetKernelStatus(var_key=None):
    "Get kernel status"
    if (type(var_key) == list) | (type(var_key) == tuple):
        status_list = []
        for var_elem in var_key:
            var_value = GetKernelStatus(var_elem)
            status_list.append(var_value)
        return status_list
    elif var_key == None:
        status_dict = {}
        name_list = GetFloatParamNames() + GetIntParamNames() + GetBoolParamNames()
        for param_name in name_list:
            val = GetKernelStatus(param_name)
            status_dict[param_name] = val
        return status_dict
    elif (type(var_key) == str) | (type(var_key) == bytes):
        if IsFloatParam(var_key):
            return GetFloatParam(var_key)
        elif IsIntParam(var_key):
            return GetIntParam(var_key)
        elif IsBoolParam(var_key):
            return GetBoolParam(var_key)
        else:
            raise ValueError("Unknown parameter in GetKernelStatus", var_key)
    else:
        raise ValueError("Unknown key type in GetSynGroupStatus", type(var_key))


def SetKernelStatus(params, val=None):
    "Set kernel parameters using dictionaries"
    if (type(params) == dict) & (val == None):
        for param_name in params:
            SetKernelStatus(param_name, params[param_name])
    elif type(params) == str:
        if IsFloatParam(params):
            return SetFloatParam(params, val)
        elif IsIntParam(params):
            return SetIntParam(params, val)
        elif IsBoolParam(params):
            return SetBoolParam(params, val)
        else:
            raise ValueError("Unknown parameter in SetKernelStatus", params)
    else:
        raise ValueError("Wrong argument in SetKernelStatus")
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())


NESTGPU_RemoteCreate = _nestgpu.NESTGPU_RemoteCreate
NESTGPU_RemoteCreate.argtypes = (ctypes.c_int, c_char_p, ctypes.c_int, ctypes.c_int)
NESTGPU_Create.restype = ctypes.c_int


def RemoteCreate(i_host, model_name, n_node=1, n_ports=1, status_dict=None):
    "Create a remote neuron group"
    if type(status_dict) == dict:
        remote_node_group = RemoteCreate(i_host, model_name, n_node, n_ports)
        SetStatus(remote_node_group, status_dict)
        return remote_node_group

    elif status_dict != None:
        raise ValueError("Wrong argument in RemoteCreate")

    c_model_name = ctypes.create_string_buffer(
        to_byte_str(model_name), len(model_name) + 1
    )
    i_node = NESTGPU_RemoteCreate(
        ctypes.c_int(i_host), c_model_name, ctypes.c_int(n_node), ctypes.c_int(n_ports)
    )
    node_seq = NodeSeq(i_node, n_node)
    ret = RemoteNodeSeq(i_host, node_seq)
    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())
    return ret


NESTGPU_ConnectDistributedFixedIndegreeSeqSeq = (
    _nestgpu.NESTGPU_ConnectDistributedFixedIndegreeSeqSeq
)
NESTGPU_ConnectDistributedFixedIndegreeSeqSeq.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)

NESTGPU_ConnectDistributedFixedIndegreeSeqSeq.restype = ctypes.c_int

NESTGPU_ConnectDistributedFixedIndegreeGroupSeq = (
    _nestgpu.NESTGPU_ConnectDistributedFixedIndegreeGroupSeq
)
NESTGPU_ConnectDistributedFixedIndegreeGroupSeq.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)

NESTGPU_ConnectDistributedFixedIndegreeGroupSeq.restype = ctypes.c_int

NESTGPU_ConnectDistributedFixedIndegreeSeqGroup = (
    _nestgpu.NESTGPU_ConnectDistributedFixedIndegreeSeqGroup
)
NESTGPU_ConnectDistributedFixedIndegreeSeqGroup.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)

NESTGPU_ConnectDistributedFixedIndegreeSeqGroup.restype = ctypes.c_int

NESTGPU_ConnectDistributedFixedIndegreeGroupGroup = (
    _nestgpu.NESTGPU_ConnectDistributedFixedIndegreeGroupGroup
)
NESTGPU_ConnectDistributedFixedIndegreeGroupGroup.argtypes = (
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
)

NESTGPU_ConnectDistributedFixedIndegreeGroupSeq.restype = ctypes.c_int


def ConnectDistributedFixedIndegree(
    source_host_list,
    source_group_list,
    target_host_list,
    target_group_list,
    indegree,
    host_group,
    syn_dict,
):
    "Connect a list of source node groups to a list of target node groups on different mpi hosts with the \
    fixed-indegree rule"
    if (type(source_host_list) != list and type(source_host_list) != tuple) or (
        type(target_host_list) != list and type(target_host_list) != tuple
    ):
        raise ValueError("Error in host list type")
    if (type(source_group_list) != list) and (type(source_group_list) != tuple):
        raise ValueError("Unknown source group list type")
    if len(source_host_list) != len(source_group_list):
        raise ValueError("Inconsistent size of source_host_list and source_group_list")
    if type(source_group_list[0]) == NodeSeq:
        for source_group in source_group_list:
            if type(source_group) != NodeSeq:
                raise ValueError("Inconsistent source group types")
    elif type(source_group_list[0]) == list or type(source_group_list[0]) == tuple:
        for source_group in source_group_list:
            if type(source_group) != list and type(source_group) != tuple:
                raise ValueError("Inconsistent source group types")
    else:
        raise ValueError("Unknown source node type")

    if (type(target_group_list) != list) and (type(target_group_list) != tuple):
        raise ValueError("Unknown target group list type")
    if len(target_host_list) != len(target_group_list):
        raise ValueError("Inconsistent size of target_host_list and target_group_list")

    if type(target_group_list[0]) == NodeSeq:
        for target_group in target_group_list:
            if type(target_group) != NodeSeq:
                raise ValueError("Inconsistent target group types")
    elif type(target_group_list[0]) == list or type(target_group_list[0]) == tuple:
        for target_group in target_group_list:
            if type(target_group) != list and type(target_group) != tuple:
                raise ValueError("Inconsistent target group types")
    else:
        raise ValueError("Unknown target node type")

    gc.disable()  # temporarily disable garbage collection
    SynSpecInit()

    # array_size = RuleArraySize(conn_dict, source, target)    # not used for now

    for param_name in syn_dict:
        if SynSpecIsIntParam(param_name):
            SetSynSpecIntParam(param_name, syn_dict[param_name])
        elif SynSpecIsFloatParam(param_name):
            fpar = syn_dict[param_name]
            # if (type(fpar)==dict): # not used for now
            #    SetSynParamFromArray(param_name, fpar, array_size)
            # else:
            SetSynSpecFloatParam(param_name, fpar)

        elif SynSpecIsFloatPtParam(param_name):
            SetSynSpecFloatPtParam(param_name, syn_dict[param_name])
        else:
            raise ValueError("Unknown synapse parameter")

    source_host_arr = (ctypes.c_int * len(source_host_list))(*source_host_list)
    source_host_arr_pt = ctypes.cast(source_host_arr, ctypes.c_void_p)
    target_host_arr = (ctypes.c_int * len(target_host_list))(*target_host_list)
    target_host_arr_pt = ctypes.cast(target_host_arr, ctypes.c_void_p)

    if type(source_group_list[0]) == NodeSeq:
        source_i0_list = []
        source_n_list = []
        for source_seq in source_group_list:
            source_i0_list.append(source_seq.i0)
            source_n_list.append(source_seq.n)

        source_i0_arr = (ctypes.c_int * len(source_i0_list))(*source_i0_list)
        source_i0_arr_pt = ctypes.cast(source_i0_arr, ctypes.c_void_p)
    else:
        source_pt_list = []
        source_n_list = []
        for source_group in source_group_list:
            source_arr = (ctypes.c_int * len(source_group))(*source_group)
            source_arr_pt = ctypes.cast(source_arr, ctypes.c_void_p)
            source_pt_list.append(source_arr_pt)
            source_n_list.append(len(source_group))
        source_pt_arr = (ctypes.c_void_p * len(source_pt_list))(*source_pt_list)

    source_n_arr = (ctypes.c_int * len(source_n_list))(*source_n_list)
    source_n_arr_pt = ctypes.cast(source_n_arr, ctypes.c_void_p)

    if type(target_group_list[0]) == NodeSeq:
        target_i0_list = []
        target_n_list = []
        for target_seq in target_group_list:
            target_i0_list.append(target_seq.i0)
            target_n_list.append(target_seq.n)

        target_i0_arr = (ctypes.c_int * len(target_i0_list))(*target_i0_list)
        target_i0_arr_pt = ctypes.cast(target_i0_arr, ctypes.c_void_p)
    else:
        target_pt_list = []
        target_n_list = []
        for target_group in target_group_list:
            target_arr = (ctypes.c_int * len(target_group))(*target_group)
            target_arr_pt = ctypes.cast(target_arr, ctypes.c_void_p)
            target_pt_list.append(target_arr_pt)
            target_n_list.append(len(target_group))
        target_pt_arr = (ctypes.c_void_p * len(target_pt_list))(*target_pt_list)

    target_n_arr = (ctypes.c_int * len(target_n_list))(*target_n_list)
    target_n_arr_pt = ctypes.cast(target_n_arr, ctypes.c_void_p)

    if (type(source_group_list[0]) == NodeSeq) and (
        type(target_group_list[0]) == NodeSeq
    ):
        ret = NESTGPU_ConnectDistributedFixedIndegreeSeqSeq(
            source_host_arr_pt,
            len(source_host_list),
            source_i0_arr_pt,
            source_n_arr_pt,
            target_host_arr_pt,
            len(target_host_list),
            target_i0_arr_pt,
            target_n_arr_pt,
            indegree,
            host_group,
        )

    elif (type(source_group_list[0]) == NodeSeq) and (
        type(target_group_list[0]) != NodeSeq
    ):
        ret = NESTGPU_ConnectDistributedFixedIndegreeSeqGroup(
            source_host_arr_pt,
            len(source_host_list),
            source_i0_arr_pt,
            source_n_arr_pt,
            target_host_arr_pt,
            len(target_host_list),
            target_pt_arr,
            target_n_arr_pt,
            indegree,
            host_group,
        )

    elif (type(source_group_list[0]) != NodeSeq) and (
        type(target_group_list[0]) == NodeSeq
    ):
        ret = NESTGPU_ConnectDistributedFixedIndegreeGroupSeq(
            source_host_arr_pt,
            len(source_host_list),
            source_pt_arr,
            source_n_arr_pt,
            target_host_arr_pt,
            len(target_host_list),
            target_i0_arr_pt,
            target_n_arr_pt,
            indegree,
            host_group,
        )

    else:
        ret = NESTGPU_ConnectDistributedFixedIndegreeGroupGroup(
            source_host_arr_pt,
            len(source_host_list),
            source_pt_arr,
            source_n_arr_pt,
            target_host_arr_pt,
            len(target_host_list),
            target_pt_arr,
            target_n_arr_pt,
            indegree,
            host_group,
        )

    if GetErrorCode() != 0:
        raise ValueError(GetErrorMessage())

    gc.enable()
    return ret


# Spatial API (SAPI) wrappers.
#
# Collective calls: all ranks make every spatial call, in the same order, with
# the same grid and population arguments. The calls that communicate between
# ranks are generate_nodes_in_grid, insert_positions_in_grid (every rank passes
# the same positions) and compute_spatial_connections; generate_tile_grid and
# the calls that create or connect nodes also rely on identical arguments on
# every rank. The get_ and view_ queries return what the local rank holds.
#
# Errors: invalid arguments raise ValueError (TypeError for values ctypes
# cannot convert). Library errors raise ValueError with the library's message:
# the library reports one global error code and message, so there are no finer
# exception classes. A mismatch between the library and the ctypes mirrors
# raises RuntimeError at the first spatial call.
#
# Results: the library hands results to Python through two collectors. The
# temporary one holds what Python copies, and free_gc empties it as a whole:
# every wrapper that copies a result converts it with _read_result, which
# releases the collector afterward. The view wrappers ask for views (as_view):
# the library keeps those, structure and data, in its view collector until
# free_view_gc, so they convert with _read_view and call no free_gc.
_nestgpu.get_abi_layout.restype = ctypes.POINTER(ll_sapi.AbiLayoutPairArray)
_nestgpu.centered_grid_origin.argtypes = (ctypes.POINTER(ll_sapi.GPStruct),)
_nestgpu.centered_grid_origin.restype = ctypes.POINTER(ll_sapi.SpaceTArray)
_nestgpu.get_parameter_names.restype = ctypes.POINTER(ll_sapi.ParameterNamesPairArray)
_nestgpu.free_gc.restype = ctypes.c_bool
_nestgpu.free_view_gc.restype = ctypes.c_bool
_nestgpu.get_rank.restype = ll_sapi.OptionalIndex
_nestgpu.get_num_processes.restype = ll_sapi.OptionalIndex
_nestgpu.get_num_threads.restype = ll_sapi.OptionalIndex
_nestgpu.set_num_threads.argtypes = (ll_sapi.vp_t,)
_nestgpu.set_num_threads.restype = ctypes.c_bool
_nestgpu.get_rng_seed.restype = ll_sapi.OptionalIndex
_nestgpu.set_rng_seed.argtypes = (ll_sapi.rng_seed_t,)
_nestgpu.set_rng_seed.restype = ctypes.c_bool
_nestgpu.get_rng_type.restype = ctypes.POINTER(ll_sapi.CharArray)
_nestgpu.set_rng_type.argtypes = (ctypes.POINTER(ll_sapi.CharArray),)
_nestgpu.set_rng_type.restype = ctypes.c_bool

_nestgpu.generate_tile_grid.argtypes = (
    ctypes.POINTER(ll_sapi.NestedTileIdxArray),
    ctypes.POINTER(ll_sapi.GPStruct),
)
_nestgpu.generate_tile_grid.restype = ctypes.c_bool

_nestgpu.generate_nodes_in_grid.argtypes = (
    ctypes.POINTER(ll_sapi.CharArray),
    ll_sapi.lnix_t,
    ctypes.POINTER(ll_sapi.TileIdxArray),
    ctypes.c_int,
    ctypes.c_uint8,
    ctypes.c_uint8,
)
_nestgpu.generate_nodes_in_grid.restype = ll_sapi.NodeGenerationResult

_nestgpu.insert_positions_in_grid.argtypes = (
    ctypes.POINTER(ll_sapi.CharArray),
    ctypes.POINTER(ll_sapi.PositionViewStruct),
    ctypes.c_int,
)
_nestgpu.insert_positions_in_grid.restype = ll_sapi.NodeInsertionResult

_nestgpu.compute_spatial_connections.argtypes = (
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ll_sapi.MPStruct),
    ctypes.POINTER(ll_sapi.CPStruct),
)
_nestgpu.compute_spatial_connections.restype = ll_sapi.OptionalIndex

_nestgpu.view_node_positions.argtypes = (
    ll_sapi.OptionalIndex,
    ctypes.POINTER(ll_sapi.MPStruct),
    ctypes.c_bool,
)
_nestgpu.view_node_positions.restype = ctypes.POINTER(ll_sapi.NodesViewStruct)

_nestgpu.view_spatial_connections.argtypes = (ctypes.c_size_t, ctypes.c_bool)
_nestgpu.view_spatial_connections.restype = ctypes.POINTER(
    ll_sapi.RemoteConnectionViewPair
)

_nestgpu.view_connection_counts.argtypes = (ctypes.c_size_t, ctypes.c_bool)
_nestgpu.view_connection_counts.restype = ctypes.POINTER(
    ll_sapi.ConnectionCountsViewStruct
)

_nestgpu.view_grid_vertices.argtypes = (ctypes.c_bool,)
_nestgpu.view_grid_vertices.restype = ctypes.POINTER(ll_sapi.GridViewStruct)

_nestgpu.get_distributed_node_sequences.argtypes = (ctypes.c_size_t,)
_nestgpu.get_distributed_node_sequences.restype = ctypes.POINTER(
    ll_sapi.TiledNodeSequencePairArray
)

_nestgpu.get_timer_data.restype = ctypes.POINTER(ll_sapi.RecordedTimesArrayPair)

_nestgpu.clear_spatial_connections.argtypes = (ctypes.c_size_t,)
_nestgpu.clear_spatial_connections.restype = ctypes.c_bool


# A stale ctypes mirror would read wrong bytes. The check runs once, at the
# first spatial call, so a mismatch does not block the rest of the simulator.
def _check_error() -> None:
    """Raise the error of the last library call, if it failed"""
    if GetErrorCode() != 0:
        message = GetErrorMessage()
        raise ValueError(
            message.decode("utf-8", "replace") if message else "Unknown library error"
        )


@cache
def _check_abi_layout() -> None:
    """Compare the library's struct layouts with the ctypes mirrors once, at
    the first spatial call. Raises RuntimeError on a mismatch. Releases the
    result collector, so every wrapper runs it before its own library call
    (see _read_result)."""
    ret = _nestgpu.get_abi_layout()
    _check_error()
    try:
        ll_sapi.check_abi_layout(ll_sapi.safe_ptr_deref(ret))
    finally:
        _free_gc()


def _spatial_call(function):
    """Decorator: run the ABI check before the first spatial call"""

    @wraps(function)
    def checked(*args, **kwargs):
        _check_abi_layout()
        return function(*args, **kwargs)

    return checked


def _read_result(ret: typing.Any, convert: typing.Callable) -> typing.Any:
    """Check the call that returned the pointer ret and convert what it points
    to. free_gc then releases the call's results, also on errors, so convert
    must copy what it keeps, unless the data was asked for as a view (kept by
    the library until free_view_gc).

    free_gc empties the library's shared result collector, not only this
    call's results. Anything read from a pointer after another library call
    that may release the collector (_parameter_names on its first use, the ABI
    check) would be freed memory: wrappers therefore read _parameter_names()
    before their own library call."""
    try:
        _check_error()
        return convert(ll_sapi.safe_ptr_deref(ret))
    finally:
        free_gc()


def _read_view(ret: typing.Any, convert: typing.Callable) -> typing.Any:
    """Check the call that returned the pointer ret and convert what it points
    to, for calls made with as_view set: the library keeps the result (its
    structure and data) until free_view_gc, so no free_gc follows a successful
    call. After a failed call free_gc runs only to clear the library's error
    state, as every library call does on entry; the failed call left nothing
    in the temporary collector."""
    try:
        _check_error()
    except ValueError:
        free_gc()
        raise
    return convert(ll_sapi.safe_ptr_deref(ret))


@_spatial_call
def get_parameter_names() -> typing.Dict[str, typing.List[str]]:
    """The names the library accepts, by registry or parameter group (e.g.
    "random_generators"), as lists of strings. The "unary_functions" and
    "displacement_functions" are also reachable as nestgpu.spatial
    expressions."""
    return _read_result(
        _nestgpu.get_parameter_names(), ll_sapi.parameter_name_pair_array_to_dict
    )


# One dict shared by every spatial call: read it, never change it. The first
# call queries the library and releases its result collector (see
# _read_result for why wrappers read it before their own library call).
@cache
def _parameter_names() -> typing.Dict[str, typing.List[str]]:
    """The cached names of get_parameter_names"""
    return get_parameter_names()


# Undecorated, for _check_abi_layout: the decorated free_gc would run the
# check again before its result is cached
def _free_gc() -> None:
    ret = _nestgpu.free_gc()
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def free_gc() -> None:
    """Release the results of the library calls read so far. The wrappers call
    it after reading results; view arrays are not affected (see free_view_gc)."""
    _free_gc()


@_spatial_call
def free_view_gc() -> None:
    """Release the data behind view_node_positions, view_connection_counts and
    view_grid_vertices, and the index tables of view_spatial_connections,
    which the library keeps until this call: every such view is invalid
    afterward, all at once (the connection data itself stays until
    clear_spatial_connections), and the data builds up until then, so call it
    once the views are no longer needed. The get_ functions copy their data
    and do not use this collector."""
    ret = _nestgpu.free_view_gc()
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def get_rank() -> int:
    """The local rank: the MPI rank of this process"""
    ret = _nestgpu.get_rank()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def get_num_processes() -> int:
    """The number of processes"""
    ret = _nestgpu.get_num_processes()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def get_num_threads() -> int:
    """The number of OpenMP threads of this process"""
    ret = _nestgpu.get_num_threads()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def set_num_threads(num_threads: int) -> None:
    """Set the number of OpenMP threads of this process (at least 1). Raises
    ValueError once random numbers were drawn, since the random streams are
    per thread."""
    ll_sapi.validate_param(
        "num_threads",
        num_threads,
        partial(ll_sapi.is_integer, ctype=ll_sapi.vp_t, minimum=1),
    )
    ret = _nestgpu.set_num_threads(ll_sapi.vp_t(num_threads))
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def get_rng_seed() -> int:
    """The base seed of the random number streams"""
    ret = _nestgpu.get_rng_seed()
    _check_error()
    return ll_sapi.check_optional(ret)


@_spatial_call
def set_rng_seed(seed: int) -> None:
    """Set the base seed of the random number streams (an integer of the seed
    type's width). Raises ValueError once random numbers were drawn."""
    ll_sapi.validate_param(
        "seed", seed, partial(ll_sapi.is_integer, ctype=ll_sapi.rng_seed_t)
    )
    ret = _nestgpu.set_rng_seed(ll_sapi.rng_seed_t(seed))
    _check_error()
    ll_sapi.check_bool(ret)


@_spatial_call
def get_rng_type() -> str:
    """The name of the random number generator"""
    return _read_result(_nestgpu.get_rng_type(), ll_sapi.carr_to_str)


@_spatial_call
def set_rng_type(rng_type: str) -> None:
    """Select the random number generator by name (see get_parameter_names()
    under "random_generators"). Raises ValueError once random numbers were
    drawn."""
    ll_sapi.validate_param(
        "rng_type", rng_type, "random_generators", _parameter_names()
    )
    carr = ll_sapi.str_to_carr(rng_type)
    ret = _nestgpu.set_rng_type(ctypes.byref(carr))
    _check_error()
    ll_sapi.check_bool(ret)


# Grids whose tiles are elongated beyond this ratio (see
# ll_sapi.centered_grid_layout) raise a warning: 6 rectangles, 3 x 2, stay
# below; 7, 7 x 1, do not
_CENTERED_TILE_ASPECT_LIMIT = 2


@_spatial_call
def centered_grid_params(
    num_tiles: int,
    dimensions: int,
    extent: float,
    angles: typing.Sequence[float] | None = None,
    tile_type: str | None = None,
) -> dict:
    """grid_params for generate_tile_grid: num_tiles tiles of tile_type with
    a total area (2D) or volume (3D) of extent, filling a square or cube as
    nearly as the tile count allows, centered on the origin (the mean of the
    tile centroids) and turned by angles (degrees, clockwise; 3D: about z, y,
    x). tile_type is rectangle (default), triangle or hexagon in 2D, box
    (default), triangular_prism or hexagonal_prism in 3D.

    Rectangles and boxes take the most balanced factors of num_tiles, largest
    along x, each tile spanning the side divided by its axis' factor; any
    count works. Triangles pair into rectangles (and triangular prisms into
    boxes) laid out the same way; hexagon grids take the factors with an
    even y whose edge-wrap period is closest to a square, and hexagonal
    prisms those whose prisms are closest to isotropic (height near the
    hexagon width). Triangles and hexagons need an even num_tiles or a
    single tile, else ValueError. Warns when the tiles or the period are
    elongated (e.g. a prime num_tiles).

    Call it before generate_tile_grid and adjust the result if needed, e.g.
    num_tiles = get_num_processes() for one tile per rank. Lengths are in the
    units of the node positions. The origin is computed by the library, so
    the grid is centered exactly."""
    validate = ll_sapi.validate_param
    validate(
        "num_tiles",
        num_tiles,
        partial(ll_sapi.is_integer, ctype=ll_sapi.tix_t, minimum=1),
    )
    validate(
        "dimensions",
        dimensions,
        lambda d: ll_sapi.is_integer(d, ll_sapi.dim_t) and d in (2, 3),
    )
    validate("extent", extent, lambda e: ll_sapi.is_real(e) and 0 < e < float("inf"))
    tile_types = ll_sapi.CENTERED_TILE_TYPES[dimensions]
    if tile_type is None:
        tile_type = tile_types[0]
    elif tile_type not in tile_types:
        raise ValueError(
            f"Invalid value {tile_type!r} for parameter tile_type: {dimensions}D "
            "centered grids take " + ", ".join(tile_types)
        )
    grid_dimensions, side_lengths, aspect = ll_sapi.centered_grid_layout(
        tile_type, num_tiles, dimensions, extent
    )
    # Elongated tiles have large enclosing disks for their area, which widens
    # the tile overlap tests
    if _CENTERED_TILE_ASPECT_LIMIT < aspect:
        warnings.warn(
            f"{num_tiles} tiles give a {' x '.join(map(str, grid_dimensions))} "
            f"{tile_type} grid of elongated tiles (aspect {aspect:g}); a tile "
            "count with more balanced factors gives more even tiles",
            stacklevel=3,
        )
    grid_params = {
        "grid_origin": [0.0] * dimensions,
        "grid_dimensions": grid_dimensions,
        "tile_type": tile_type,
        "tile_side_lengths": side_lengths,
        "tile_angular_offsets": list(angles) if angles is not None else [],
    }
    gps = ll_sapi.GPStruct()
    gps.from_dict(grid_params, _parameter_names())
    grid_params["grid_origin"] = _read_result(
        _nestgpu.centered_grid_origin(ctypes.byref(gps)), ll_sapi.num_arr_to_num_seq
    )
    return grid_params


# Set by generate_tile_grid from its arguments
_GRID_ARGUMENT_KEYS = frozenset(
    ("compute_splits", "num_splits", "expected_total_nodes", "expected_nodes_per_leaf")
)


@_spatial_call
def generate_tile_grid(
    grid_params: dict,
    rank_tile_ownership: str | typing.Sequence[typing.Set[int]] = "unique",
    num_splits: int = 0,
    expected_total_nodes: int = 0,
    expected_nodes_per_leaf: int = 100,
) -> None:
    """Generate the tile grid that the populations are placed in. Call it on
    every rank with the same arguments, once before creating nodes.

    grid_params holds the grid geometry (see centered_grid_params and
    get_parameter_names()); compute_splits, num_splits, expected_total_nodes
    and expected_nodes_per_leaf are set through the arguments, not in the
    dictionary. rank_tile_ownership is "unique" (one tile per rank: needs as
    many tiles as processes; default), "round_robin", "shared" (every rank
    owns every tile), or one collection of tile indexes per rank. With
    expected_total_nodes above 0 the number of splits is computed from
    expected_total_nodes and expected_nodes_per_leaf and num_splits is
    ignored; otherwise num_splits is the number of splits (0 for none). Raises
    ValueError for invalid arguments and for library errors."""
    reserved = _GRID_ARGUMENT_KEYS & grid_params.keys()
    if reserved:
        raise ValueError(
            f"Set {', '.join(sorted(reserved))} through the arguments of "
            "generate_tile_grid, not in grid_params"
        )
    if (0 < expected_total_nodes) and not (0 < expected_nodes_per_leaf):
        raise ValueError(
            "Need to set both expected total nodes and nodes per leaf to compute splits"
        )
    gps = ll_sapi.GPStruct()
    gps.from_dict(
        grid_params
        | {
            "compute_splits": (0 < expected_total_nodes),
            "num_splits": num_splits,
            "expected_total_nodes": expected_total_nodes,
            "expected_nodes_per_leaf": expected_nodes_per_leaf,
        },
        _parameter_names(),
    )
    rank_tile_ownership = ll_sapi.check_rank_tile_ownership(
        rank_tile_ownership,
        ll_sapi.num_arr_to_num_seq(gps.grid_dimensions),
        get_num_processes(),
    )
    rto_arr = ll_sapi.nested_num_seq_to_nested_arr(
        ll_sapi.NestedTileIdxArray, rank_tile_ownership
    )
    ret = _nestgpu.generate_tile_grid(ctypes.byref(rto_arr), ctypes.byref(gps))
    _check_error()
    ll_sapi.check_bool(ret)


def _spatial_node_seq(
    sequence: ll_sapi.SpatialNodeSequence,
    total_length: int,
    status_dict: dict | None,
) -> ll_sapi.SpatialNodeSeq:
    """The handle of a new population; status_dict is applied to its local
    nodes, after the nodes exist. A negative local index means the local rank
    holds none of them."""
    if sequence.second_ < 0:
        return ll_sapi.SpatialNodeSeq(sequence.first_, total_length)
    if sequence.third_ < 1:
        raise ValueError("Malformed spatial node sequence")
    if status_dict is not None:
        SetStatus(NodeSeq(sequence.second_, sequence.third_), status_dict)
    return ll_sapi.SpatialNodeSeq(
        sequence.first_, total_length, sequence.second_, sequence.third_
    )


@_spatial_call
def generate_nodes_in_grid(
    model_name: str,
    num_nodes: int = 1,
    num_ports: int = 1,
    status_dict: dict | None = None,
    tiles: typing.Set[int] | None = None,
    grid_distribution_mode: str | int = "balanced",
    tile_distribution_mode: str | int = "squeezed",
) -> ll_sapi.SpatialNodeSeq:
    """Create num_nodes nodes of model_name with num_ports receptor ports and
    place them in the tile grid at generated positions. Collective: call it on
    every rank with the same arguments.

    tiles restricts the placement to a set of tile indexes (all tiles when
    empty or None). grid_distribution_mode and tile_distribution_mode name or
    number the distribution modes of the library (see get_parameter_names()).
    status_dict is applied to the local rank's nodes after they are created.
    Returns the population handle, to pass to the other spatial calls. Raises
    ValueError for invalid arguments and for library errors, with the
    library's message."""
    ll_sapi.validate_param(
        "num_nodes",
        num_nodes,
        partial(ll_sapi.is_integer, ctype=ll_sapi.lnix_t, minimum=1),
    )
    ll_sapi.validate_param(
        "num_ports",
        num_ports,
        partial(ll_sapi.is_integer, ctype=ctypes.c_int, minimum=0),
    )
    tiles_arr = ll_sapi.TileIdxArray()
    if tiles is not None and len(tiles) > 0:
        if not all(ll_sapi.is_integer(t, ll_sapi.tix_t, minimum=0) for t in tiles):
            raise ValueError("Invalid tile index in tile set")
        tiles_arr = ll_sapi.num_seq_to_num_arr(ll_sapi.TileIdxArray, tiles)
    c_mname = ll_sapi.str_to_carr(model_name)
    grid_mode = ll_sapi.parse_distribution_mode(
        grid_distribution_mode, _parameter_names()
    )
    tile_mode = ll_sapi.parse_distribution_mode(
        tile_distribution_mode, _parameter_names()
    )
    ret = _nestgpu.generate_nodes_in_grid(
        ctypes.byref(c_mname),
        ll_sapi.lnix_t(num_nodes),
        ctypes.byref(tiles_arr),
        ctypes.c_int(num_ports),
        grid_mode,
        tile_mode,
    )
    _check_error()
    ll_sapi.check_bool(ret.first_)
    return _spatial_node_seq(ret.second_, num_nodes, status_dict)


@_spatial_call
def insert_positions_in_grid(
    model_name: str,
    positions: typing.Sequence[typing.Sequence[float]],
    num_ports: int = 1,
    status_dict: dict | None = None,
) -> typing.Tuple[ll_sapi.SpatialNodeSeq, typing.List[typing.List[float]]]:
    """Create one node of model_name per position and place it in the tile
    grid. Collective: every rank passes the same positions, since each rank
    decides from them which nodes it holds.

    positions are point-major, [[x, y(, z)], ...] with as many coordinates as
    the grid has dimensions. status_dict is applied to the local rank's nodes
    after they are created. Returns the population handle and the leftover
    positions, in the same layout, that fall outside the grid and got no node;
    the population has len(positions) - len(leftovers) nodes. Raises
    ValueError for an empty position collection, invalid arguments, library
    errors, and when no position could be inserted."""
    if positions is None or len(positions) < 1:
        raise ValueError("Cannot insert empty position collection")
    ll_sapi.validate_param(
        "num_ports",
        num_ports,
        partial(ll_sapi.is_integer, ctype=ctypes.c_int, minimum=0),
    )
    c_mname = ll_sapi.str_to_carr(model_name)
    c_pos = ll_sapi.PositionViewStruct()
    c_pos.from_tuple(positions)  # copy 1
    ret = _nestgpu.insert_positions_in_grid(
        ctypes.byref(c_mname),
        ctypes.byref(c_pos),
        ctypes.c_int(num_ports),
    )  # internal cpp copy 2 + C leftovers
    del c_pos  # delete copy 1
    leftovers = _read_result(ret.third_, ll_sapi.PositionViewStruct.to_tuple)
    ll_sapi.check_bool(ret.first_)
    return (
        _spatial_node_seq(ret.second_, len(positions) - len(leftovers), status_dict),
        leftovers,
    )


_SYNSPEC_KEYS = ("receptor", "synapse_group")


@_spatial_call
def compute_spatial_connections(
    sp_ns_source: ll_sapi.SpatialNodeSeq,
    sp_ns_target: ll_sapi.SpatialNodeSeq,
    mask_params: dict,
    conn_params: dict,
    synspec_params: dict | None = None,
) -> int:
    """Compute the connections from the source to the target population and
    create them in the simulator. Collective: call it on every rank with the
    same arguments; the ranks exchange the connections they compute.

    mask_params and conn_params hold the mask and the connection rule (see
    get_parameter_names()). In conn_params the probability, weight and delay
    are given either as nestgpu.spatial expressions (or real numbers) under
    "p", "weight" and "delay", or as the raw keys prob_*, weight_* and delay_*
    (see spatial.expand_connection_params); not both for the same quantity.
    synspec_params accepts only "receptor" and "synapse_group" (an int or a
    SynGroup); it sets the global SynSpec after mask_params and conn_params
    were validated. Returns the connection index
    for get_/view_spatial_connections, get_/view_connection_counts and
    clear_spatial_connections. Raises ValueError for invalid arguments and
    for library errors, and TypeError for a "p", "weight" or "delay" value that
    is neither a spatial expression nor a real number."""
    synspec_params = synspec_params or {}
    if any(param_name not in _SYNSPEC_KEYS for param_name in synspec_params):
        raise ValueError(
            "Only receptor port or synapse group parameters are possible SynSpec arguments for spatial connections"
        )
    # Validate everything before changing the global SynSpec
    mps = ll_sapi.MPStruct()
    mps.from_dict(mask_params, _parameter_names())
    cps = ll_sapi.CPStruct()
    cps.from_dict(spatial.expand_connection_params(conn_params), _parameter_names())
    for param_name, val in synspec_params.items():
        if (param_name == "synapse_group") and isinstance(val, SynGroup):
            val = val.i_syn_group
        SetSynSpecIntParam(param_name, val)
    ret = _nestgpu.compute_spatial_connections(
        ctypes.c_size_t(sp_ns_source.spatial_index),
        ctypes.c_size_t(sp_ns_target.spatial_index),
        ctypes.byref(mps),
        ctypes.byref(cps),
    )
    _check_error()
    return ll_sapi.check_optional(ret)


def _view_node_positions(
    sp_node_seq: ll_sapi.SpatialNodeSeq | None, mask_params: dict | None, as_view: bool
) -> typing.Any:
    """The library call shared by get_ and view_node_positions. With as_view
    the library keeps the result in its view collector and the caller reads it
    with _read_view; otherwise the caller copies it with _read_result, which
    releases it with the rest."""
    c_opt = ll_sapi.OptionalIndex()
    if sp_node_seq is not None:
        c_opt.first_ = True
        c_opt.second_ = sp_node_seq.spatial_index
    mps = ll_sapi.MPStruct()
    if mask_params is not None:
        mps.from_dict(mask_params, _parameter_names())
    return _nestgpu.view_node_positions(c_opt, ctypes.byref(mps), as_view)


@_spatial_call
def get_node_positions(
    sp_node_seq: ll_sapi.SpatialNodeSeq | None = None, mask_params: dict | None = None
) -> typing.Tuple[
    typing.List[int],
    typing.List[typing.List[float]],
]:
    """The indexes and positions of the nodes the local rank holds, as copies
    (lists). Returns (indexes, coordinates): coordinates has one list per
    dimension (all x, then all y, ...), each as long as indexes, so the
    position of node i is [c[i] for c in coordinates]. Both are empty when no
    node qualifies. sp_node_seq restricts the result to one population (all
    populations when None); mask_params restricts it to the nodes inside a
    source mask (see get_parameter_names()). Raises ValueError for invalid
    arguments and for library errors."""
    return _read_result(
        _view_node_positions(sp_node_seq, mask_params, False),
        ll_sapi.NodesViewStruct.to_tuple,
    )


@_spatial_call
def view_node_positions(
    sp_node_seq: ll_sapi.SpatialNodeSeq | None = None, mask_params: dict | None = None
) -> tuple:
    """Like get_node_positions, but returns NumPy arrays (indexes, coordinates)
    of shapes (nodes,) and (dimensions, nodes) that are read-only zero-copy
    views of library memory, valid until free_view_gc(). Raises RuntimeError
    without NumPy."""
    return _read_view(
        _view_node_positions(sp_node_seq, mask_params, True),
        ll_sapi.NodesViewStruct.to_np_data,
    )


def _check_conn_index(conn_index: int) -> None:
    """Check the type and width of a connection index; the library rejects
    unknown indexes"""
    ll_sapi.validate_param(
        "conn_index", conn_index, partial(ll_sapi.is_integer, ctype=ctypes.c_size_t)
    )


@_spatial_call
def get_spatial_connections(
    conn_index: int,
) -> typing.Tuple[
    typing.Dict[
        int,
        typing.List[
            typing.Tuple[
                typing.List[int],
                typing.List[int],
                typing.List[float],
                typing.List[float],
            ]
        ],
    ],
    typing.Dict[
        int,
        typing.List[
            typing.Tuple[
                typing.List[int],
                typing.List[int],
                typing.List[float],
                typing.List[float],
            ]
        ],
    ],
]:
    """The connections of conn_index (from compute_spatial_connections) that
    involve the local rank, as copies (lists). Returns (incoming, outgoing), each a
    dict keyed by the source rank for incoming and the target rank for
    outgoing connections (the local rank's own number holds the connections
    that stay on the local rank) to a list of partitions; a partition is a tuple
    (sources, targets, weights, delays) of equally long lists. Raises
    ValueError for an unknown index and for library errors."""
    _check_conn_index(conn_index)
    return _read_result(
        _nestgpu.view_spatial_connections(ctypes.c_size_t(conn_index), False),
        lambda pair: (
            ll_sapi.connection_view_pair_array_to_dict(pair.first_),
            ll_sapi.connection_view_pair_array_to_dict(pair.second_),
        ),
    )


@_spatial_call
def view_spatial_connections(
    conn_index: int,
) -> typing.Tuple[
    typing.Dict[int, typing.List[tuple]],
    typing.Dict[int, typing.List[tuple]],
]:
    """Like get_spatial_connections, but each partition is a tuple of four
    NumPy arrays that are read-only zero-copy views. The data is the
    library's connection storage of conn_index: it stays valid until
    clear_spatial_connections(conn_index) or a reset of the library, and is
    not released by free_view_gc (which releases only the view's index
    tables, kept by the library until then). Raises RuntimeError without
    NumPy."""
    _check_conn_index(conn_index)
    return _read_view(
        _nestgpu.view_spatial_connections(ctypes.c_size_t(conn_index), True),
        lambda pair: (
            ll_sapi.connection_view_pair_array_to_np_dict(pair.first_),
            ll_sapi.connection_view_pair_array_to_np_dict(pair.second_),
        ),
    )


@_spatial_call
def get_connection_counts(
    conn_index: int,
) -> typing.Tuple[
    typing.Tuple[typing.List[int], typing.List[int]],
    typing.Tuple[typing.List[int], typing.List[int]],
]:
    """The number of connections of conn_index the local rank receives, per
    source rank, and sends, per target rank (the local rank included), as copies
    (lists). Returns ((source_ranks, counts), (target_ranks, counts)). Raises
    ValueError for an unknown index and for library errors."""
    _check_conn_index(conn_index)
    return _read_result(
        _nestgpu.view_connection_counts(ctypes.c_size_t(conn_index), False),
        ll_sapi.ConnectionCountsViewStruct.to_tuple,
    )


@_spatial_call
def view_connection_counts(
    conn_index: int,
) -> typing.Tuple[
    tuple,
    tuple,
]:
    """Like get_connection_counts, but the four arrays are NumPy arrays
    that are read-only zero-copy views of library memory, valid until
    free_view_gc(). Raises RuntimeError without NumPy."""
    _check_conn_index(conn_index)
    return _read_view(
        _nestgpu.view_connection_counts(ctypes.c_size_t(conn_index), True),
        ll_sapi.ConnectionCountsViewStruct.to_np_data,
    )


@_spatial_call
def get_grid_vertices() -> typing.Tuple[
    typing.List[int],
    typing.List[typing.List[typing.List[float]]],
    typing.List[typing.List[typing.List[typing.List[float]]]],
]:
    """The vertices of the grid's tiles and leaves, as copies (nested lists).
    Returns (tile_indexes, tile_vertices, leaf_vertices): tile_vertices is
    indexed [tile][vertex][dimension] and leaf_vertices
    [tile][leaf][vertex][dimension]. Empty lists when there are none. Raises
    ValueError for library errors, e.g. before generate_tile_grid."""
    return _read_result(
        _nestgpu.view_grid_vertices(False), ll_sapi.GridViewStruct.to_tuple
    )


@_spatial_call
def view_grid_vertices() -> tuple:
    """Like get_grid_vertices, but returns NumPy arrays (tile_indexes,
    tile_vertices, leaf_vertices) that are read-only zero-copy views of
    library memory, valid until free_view_gc(). Raises RuntimeError without
    NumPy."""
    return _read_view(
        _nestgpu.view_grid_vertices(True), ll_sapi.GridViewStruct.to_np_data
    )


@_spatial_call
def get_distributed_node_sequences(
    sp_node_seq: ll_sapi.SpatialNodeSeq,
) -> typing.Dict[int, typing.Dict[int, typing.Tuple[int, int]]]:
    """The node sequences of a population by rank and tile: {rank: {tile
    index: (first node index, number of nodes)}}"""
    return _read_result(
        _nestgpu.get_distributed_node_sequences(
            ctypes.c_size_t(sp_node_seq.spatial_index)
        ),
        ll_sapi.tiled_node_sequence_pair_array_to_dict,
    )


@_spatial_call
def get_timer_data() -> typing.Dict[str, float | typing.List[float]]:
    """The recorded times by timer name: a float for the timers of the local rank
    and a list with one entry per thread for the per-thread timers"""
    return _read_result(
        _nestgpu.get_timer_data(),
        lambda pair: (
            ll_sapi.rank_timer_data_pair_array_to_dict(pair.first_)
            | ll_sapi.thread_timer_data_pair_array_to_dict(pair.second_)
        ),
    )


@_spatial_call
def clear_spatial_connections(conn_index: int) -> None:
    """Release the library's connection storage of conn_index, which
    invalidates the views of view_spatial_connections(conn_index). The
    connections already created in the simulator remain. Raises ValueError
    for an unknown index."""
    _check_conn_index(conn_index)
    ret = _nestgpu.clear_spatial_connections(ctypes.c_size_t(conn_index))
    _check_error()
    ll_sapi.check_bool(ret)
