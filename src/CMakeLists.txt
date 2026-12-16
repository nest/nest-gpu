# src/CMakeLists.txt
#
# This file is part of NEST GPU.
#
# Copyright (C) 2004 The NEST Initiative
#
# NEST GPU is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 2 of the License, or
# (at your option) any later version.
#
# NEST GPU is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>.

set( nestgpu_kernel_sources
input_spike_buffer.cu
connect.cu
conn12b.cu
conn16b.cu
connect_rules.cu
remote_connect.cu
nestgpu.cu
aeif_cond_alpha.cu
aeif_cond_alpha_multisynapse.cu
aeif_cond_beta.cu
aeif_cond_beta_multisynapse.cu
aeif_psc_alpha.cu
aeif_psc_alpha_multisynapse.cu
aeif_psc_delta.cu
aeif_psc_exp.cu
aeif_psc_exp_multisynapse.cu
base_neuron.cu
copass_kernels.cu
copass_sort.cu
distribution.cu
ext_neuron.cu
getRealTime.cu
get_spike.cu
iaf_psc_alpha.cu
iaf_psc_exp.cu
iaf_psc_exp_g.cu
iaf_psc_exp_hc.cu
izhikevich_cond_beta.cu
izhikevich.cu
izhikevich_psc_exp_2s.cu
izhikevich_psc_exp_5s.cu
izhikevich_psc_exp.cu
multimeter.cu
nested_loop.cu
neuron_models.cu
node_group.cu
parrot_neuron.cu
poiss_gen.cu
prefix_scan.cu
propagator_stability.cu
random.cu
rev_spike.cu
rk5.cu
scan.cu
send_spike.cu
spike_buffer.cu
spike_detector.cu
spike_generator.cu
remote_spike.cu
mpi_comm.cu
stdp.cu
syn_model.cu
test_syn_model.cu
user_m1.cu
user_m2.cu
utilities.cu
)

# Public headers: installed, and their directory is an include directory
# of the library and of every target that links it.
set( nestgpu_kernel_headers
input_spike_buffer.h
connect.h
conn12b.h
conn16b.h
connect_rules.h
connect_spec.h
remote_connect.h
nestgpu.h
aeif_cond_alpha.h
aeif_cond_alpha_kernel.h
aeif_cond_alpha_multisynapse.h
aeif_cond_alpha_multisynapse_kernel.h
aeif_cond_alpha_multisynapse_rk5.h
aeif_cond_beta.h
aeif_cond_beta_kernel.h
aeif_cond_beta_multisynapse.h
aeif_cond_beta_multisynapse_kernel.h
aeif_cond_beta_multisynapse_rk5.h
aeif_psc_alpha.h
aeif_psc_alpha_kernel.h
aeif_psc_alpha_multisynapse.h
aeif_psc_alpha_multisynapse_kernel.h
aeif_psc_alpha_multisynapse_rk5.h
aeif_psc_delta.h
aeif_psc_delta_kernel.h
aeif_psc_delta_rk5.h
aeif_psc_exp.h
aeif_psc_exp_kernel.h
aeif_psc_exp_multisynapse.h
aeif_psc_exp_multisynapse_kernel.h
aeif_psc_exp_multisynapse_rk5.h
base_neuron.h
copass_kernels.h
copass_sort.h
cuda_error.h
distribution.h
ext_neuron.h
getRealTime.h
get_spike.h
iaf_psc_alpha.h
iaf_psc_exp_g.h
iaf_psc_exp.h
iaf_psc_exp_hc.h
iaf_psc_exp_hc_params.h
izhikevich_cond_beta.h
izhikevich_cond_beta_kernel.h
izhikevich_cond_beta_rk5.h
izhikevich.h
izhikevich_psc_exp_2s.h
izhikevich_psc_exp_5s.h
izhikevich_psc_exp.h
multimeter.h
nested_loop.h
neuron_models.h
ngpu_exception.h
node_group.h
parrot_neuron.h
poiss_gen.h
poiss_gen_variables.h
prefix_scan.h
propagator_stability.h
random.h
rev_spike.h
rk5_const.h
rk5.h
rk5_interface.h
scan.h
send_spike.h
spike_buffer.h
spike_detector.h
spike_generator.h
remote_spike.h
mpi_comm.h
stdp.h
syn_model.h
test_syn_model.h
user_m1.h
user_m1_kernel.h
user_m1_rk5.h
user_m2.h
user_m2_kernel.h
user_m2_rk5.h
utilities.h
)

add_library( nestgpu_kernel STATIC ${nestgpu_kernel_sources} )
# Header file set: its directory becomes an include directory of the library
# and its users, and install( TARGETS ) installs the headers.
target_sources( nestgpu_kernel PUBLIC FILE_SET HEADERS FILES ${nestgpu_kernel_headers} )
# Separable compilation: kernels call device functions defined in other .cu
# files. libnestgpu.so is built from C++ only, so nothing would device-link
# these objects there: CUDA_RESOLVE_DEVICE_SYMBOLS makes this static library
# do the device link itself.
set_target_properties( nestgpu_kernel PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

# PUBLIC: the headers that nestgpu_C.cpp includes use the CUDA runtime,
# driver and cuRAND headers and mpi.h, and the user options must reach every
# compilation of them. libm is only linked (a static library still passes
# PRIVATE libraries on to the final link).
target_link_libraries( nestgpu_kernel PUBLIC
    CUDA::cuda_driver
    ${NESTGPU_CUDA_RUNTIME_LIBRARIES}
    MPI::MPI_CXX
    nestgpu_user_options
    nestgpu_config
)
target_link_libraries( nestgpu_kernel PRIVATE m )

# --maxrregcount and --ptxas-options (with-maxrregcount, with-ptxas-options).
target_compile_options( nestgpu_kernel PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:${NESTGPU_CUDA_KERNEL_OPTIONS}>" )

# Only with -Dwith-ltdl; a static library passes it on to the final link.
if ( TARGET LTDL::LTDL )
  target_link_libraries( nestgpu_kernel PRIVATE LTDL::LTDL )
endif ()

# The headers only: the static library is linked into libnestgpu.so.
install( TARGETS nestgpu_kernel
    ARCHIVE EXCLUDE_FROM_ALL
    FILE_SET HEADERS DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nestgpu )
