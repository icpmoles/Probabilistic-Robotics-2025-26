#include <iostream>
#include <sys/time.h>
#include <fstream>
#include "get_time.h"

#include "2d/kd_icp_2d.h"
using TraitsType             = KD_ICP_2D_Traits;
#include "typedefs.h"

#define __USE_CUDA__
#include "kd_icp_main.cpp"
