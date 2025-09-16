#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/StdVector>
#include <iostream>
#include <fstream>

using namespace std;

template <typename V>
inline V clamp(const V& v, float max_norm){
  float n=fabs(v.norm());
  if (n<max_norm)
    return v;
  float scale=max_norm/n;
  return v*scale;
}

struct Vehicle3D;

struct Camera {
  Camera(Vehicle3D& v,
         Eigen::Matrix3f K_,
         Eigen::Vector2f image_size_);
  Vehicle3D& vehicle;
  Eigen::Matrix3f K;
  Eigen::Vector2f image_size;
  Eigen::Isometry3f pose_on_robot =Eigen::Isometry3f::Identity();
  std::pair<bool, Eigen::Vector2f> project();
  float max_z=30;
  float min_z=0.1;

  void dumpParams(ostream& os) const {
    os << "K, camera_matrix" << endl;
    os << K << endl;
    os << "image_size: " << image_size.transpose() << endl;
    os << "min_z: " <<  min_z << endl;
    os << "max_z: " <<  max_z << endl;
    os << "pose_on_robot [Transformation matrix]" << endl;
    os << pose_on_robot.matrix() << endl;
  }
  
  void update();
  
  std::pair<bool, Eigen::Vector2f> project(const Eigen::Vector3f& world_point) const {
    std::pair<bool, Eigen::Vector2f> result;
    result.first=false;
    result.second.setZero();
    
    auto cp=KR*world_point+Kt;
    if (cp.z()<min_z||cp.z()>max_z) {
      return result;
    }
    result.second = cp.head<2>()/cp.z();
    if (result.second.x()<0
        || result.second.x()>image_size.x()
        || result.second.y()<0
        || result.second.y()>image_size.y()
        )
      return result;
    result.first=true;
    return result;
  }
  
  Eigen::Matrix3f KR;
  Eigen::Vector3f Kt;
};


struct Vehicle3D{
  Eigen::Isometry3f pose=Eigen::Isometry3f::Identity();
  Eigen::Vector3f tv=Eigen::Vector3f::Zero();
  Eigen::Vector3f rv=Eigen::Vector3f::Zero();
  float rv_max=0.3;
  float tv_max=0.5;
  std::vector<Camera*> cameras;
  
  void update(float dt,
              const Eigen::Vector3f& ta,
              const Eigen::Vector3f& ra) {
    tv+=ta*dt;
    rv+=ra*dt;
    tv=clamp(tv, tv_max);
    rv=clamp(rv, rv_max);
    Eigen::Isometry3f d_pose=Eigen::Isometry3f::Identity();
    float alpha=rv.norm()*dt;
    if (alpha>0)
      d_pose.linear()=Eigen::AngleAxisf(alpha, rv.normalized()).toRotationMatrix();
    d_pose.translation()=tv*dt;
    pose=pose*d_pose;
    for (auto& c: cameras) {
      c->update();
    }
  }
};


Camera::Camera(Vehicle3D& v, 
         Eigen::Matrix3f K_,
         Eigen::Vector2f image_size_):
  vehicle(v),
  K(K_),
  image_size(image_size_){
  v.cameras.push_back(this);
}

void Camera::update() {
  auto world_in_cam=(vehicle.pose*pose_on_robot).inverse();
  KR=K*world_in_cam.linear();
  Kt=K*world_in_cam.translation();
}

using Vector3fVector = std::vector<Eigen::Vector3f>;

struct CamObs{
  int camera_id;
  int landmark_id;
  Eigen::Vector2f image_point;
  CamObs(int cid, int lid, const Eigen::Vector2f imp):
    camera_id(cid),
    landmark_id(lid),
    image_point(imp){}
};

ostream& operator << (ostream& os, const CamObs& obs) {
  os << "[ cid: " << obs.camera_id
     << " lid: " << obs.landmark_id
     << " imp: " << obs.image_point.transpose() <<" ]";
  return os;
}

int main() {
  int n_steps=1000;
  int n_landmarks=1000;
  float world_scale=100;
  Vector3fVector points(n_landmarks);
  for (int i=0; i<n_landmarks; ++i) {
    points[i]=Eigen::Vector3f::Random()*world_scale;
  }

  ofstream map_os("map.dat");
  map_os << "#map" << endl;
  for (size_t k=0; k<points.size(); ++k) {
    map_os << "id: "<<  k << " point:" << points[k].transpose() << endl;
  }

  Vehicle3D v;
  Eigen::Matrix3f K;
  K <<
    120,   0, 320,
    0,   120, 240,
    0,     0,   1;
  Eigen::Vector2f image_size(640, 480);

  Camera c0(v, K, image_size);
  Camera c1(v, K, image_size);
  Camera c2(v, K, image_size);

  Eigen::Matrix3f R_cam;
  R_cam <<
    0, -1, 0,
    0,  0, -1,
    1,  0, 0;
  c0.pose_on_robot.linear()=R_cam;
  c1.pose_on_robot.linear()=R_cam;
  c2.pose_on_robot.linear()=R_cam;
  c0.pose_on_robot.translation()=Eigen::Vector3f(0, -0.5, 0);
  c1.pose_on_robot.translation()=Eigen::Vector3f(0,  0.5, 0);
  c2.pose_on_robot.translation()=Eigen::Vector3f(0,  0,   0.5);

  float dt=0.1;

  Eigen::Matrix3f R_scale=Eigen::Matrix3f::Identity();
  R_scale <<
    0.01, 0, 0,
    0,    0.01, 0,
    0,    0,   0.2;

  ofstream traj_os ("traj.dat");
  traj_os << "#trajectory" << endl;
  traj_os << "#pose_format: tx ty tz qx qy qz qw" << endl;

  ofstream meas_os ("meas.dat");
  meas_os << "#measurements" << endl;
  meas_os << "#cid: camera_id" << endl;
  meas_os << "#lid: landmark_id" << endl;
  meas_os << "#imp: image_point (col, row)" << endl;
  meas_os << "#EPOCH marks the epoch, the measurements follow" << endl;

  ofstream param_os ("param.dat");
  param_os << "#parameters of cameras" << endl << endl;
  for (size_t cam_num=0; cam_num<v.cameras.size(); ++cam_num) {
    auto cam=v.cameras[cam_num];
    param_os << "camera_num: " << cam_num << endl;
    cam->dumpParams(param_os);
    param_os << endl;
  }
  
  for (int i=0; i<n_steps; ++i){
    Eigen::Vector3f ta(0.05, 0, 0);
    Eigen::Vector3f ra=R_scale*Eigen::Vector3f::Random();
    v.update(dt, ta, ra);
    traj_os << "epoch: " << i;
    traj_os << " pose: " << v.pose.translation().transpose() << " ";
    Eigen::Quaternionf q(v.pose.linear());
    traj_os << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;

    std::vector<CamObs> zs;
    for (size_t k=0; k<points.size(); ++k) {
      const auto&  p=points[k];
      for (size_t cam_num=0; cam_num<v.cameras.size(); ++cam_num) {
        auto cam=v.cameras[cam_num];
        auto result=cam->project(p);
        if (result.first)
          zs.push_back(CamObs(cam_num, k, result.second));
      }
    }
    meas_os << "EPOCH: " << i << endl;
    meas_os << "MEASUREMENTS: ";
    for (const auto& z:zs) {
      meas_os << z << " ";
    }
    meas_os << endl;
  }
}
