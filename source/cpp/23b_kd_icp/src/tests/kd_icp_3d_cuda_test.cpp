#include <iostream>
#include <sys/time.h>
#include <fstream>
#include "get_time.h"

#include "3d/kd_icp_3d.h"
using TraitsType             = KD_ICP_3D_Traits;
#include "typedefs.h"

#define __USE_CUDA__
#include "kd_icp_main.cpp"
