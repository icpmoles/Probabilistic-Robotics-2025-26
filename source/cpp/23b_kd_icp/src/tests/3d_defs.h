#pragma once

#include <iostream>
#include <fstream>
#include "get_time.h"
#include "3d/kd_icp_3d.h"

using TraitsType             = KD_ICP_3D_Traits;
#include "typedefs.h"        // include after having instantiated the ICP traits 

double getTime() {
  struct timeval tv;
  gettimeofday(&tv, 0);
  return (double)tv.tv_sec*1000.f+(double)tv.tv_usec*1e-3;
}


