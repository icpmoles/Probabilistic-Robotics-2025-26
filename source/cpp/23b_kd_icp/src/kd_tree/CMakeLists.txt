add_library(kd_tree_library SHARED kd_tree.cu)

target_link_libraries(kd_tree_library 
        ${CUDA_LIBRARIES})

set_target_properties(kd_tree_library PROPERTIES
                      CUDA_SEPARABLE_COMPILATION ON)
