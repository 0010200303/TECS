#ifndef TRIBOLIUM_SHARED_HPP
#define TRIBOLIUM_SHARED_HPP

#include <string>

#include "../../include/tecs.hpp"

using namespace tecs;

// Cell_types
enum CellType : int {
  Embryo = 0,
  Serosa = 1,
  Anchor = 2,
};

// upper bound on number of neighbors
int max_neighbors = 30;

// this parameter are changable by the user but default values are provided
struct CLISettings {
  bool parsing_error = false;

  bool calc_dist = true;

  float dist_max = 7.0f;
  float dist_target = 0.7f;
  float dist_initial = 1.0f;

  std::string input_path = "./examples/tribolium/initial_data/serosa.h5";
  std::string output_path = "./output/serosa";
  std::string target_surface = "./examples/tribolium/initial_data/trib_1.h5";

  float adh_embryo = 1.0f;
  float rep_embryo = 1.0f;
  float adh_serosa = 1.0f;
  float rep_serosa = 1.0f;
  float surface_attraction = 6.0f;
  float diffusion_rate = 0.01f;

  int contraction_steps = 40;
  double dt = 0.01f;
  int resolution = 40;
  int relaxation_steps = 300;
  float contraction_speed = 0.005f;

  int buffer = 1;

  // a single call to create CLISettings from command line input
  static CLISettings parse(int argc, char* argv[], bool print = true) {
    CLISettings settings;

    bool ok = Arguments("tribolium")
      .add_argument("-rc", "--neighborhood_cutoff", settings.dist_max, settings.dist_max)
      .add_argument("-tcd", "--target_cell_distance", settings.dist_target, settings.dist_target)
      .add_argument("-icd", "--initial_cell_distance", settings.dist_initial, settings.dist_initial)
      .add_argument("-i", "--input", settings.input_path, settings.input_path)
      .add_argument("-o", "--output", settings.output_path, settings.output_path)
      .add_argument("-ts", "--target_surface", settings.target_surface, settings.target_surface)
      .add_argument("-eadh", "--embryo_adhesion", settings.adh_embryo, settings.adh_embryo)
      .add_argument("-erep", "--embryo_repulsion", settings.rep_embryo, settings.rep_embryo)
      .add_argument("-sadh", "--serosa_adhesion", settings.adh_serosa, settings.adh_serosa)
      .add_argument("-srep", "--serosa_repulsion", settings.rep_serosa, settings.rep_serosa)
      .add_argument("-suat", "--surface_attraction", settings.surface_attraction, settings.surface_attraction)
      .add_argument("-diff", "--diffusion", settings.diffusion_rate, settings.diffusion_rate)
      .add_argument("-cost", "--contraction_steps", settings.contraction_steps, settings.contraction_steps)
      .add_argument("-dt", "--step_size", settings.dt, settings.dt)
      .add_argument("-rest", "--relaxation_steps", settings.relaxation_steps, settings.relaxation_steps)
      .add_argument("-cosp", "--contraction_speed", settings.contraction_speed, settings.contraction_speed)
      .add_argument("-res", "--resolution", settings.resolution, settings.resolution)
      .add_argument("-bu", "--buffer", settings.buffer, settings.buffer)
      .parse(argc, argv);

    if (ok == false)
      settings.parsing_error = true;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "-icd" || arg == "--initial_cell_distance")
        settings.calc_dist = false;
    }

    if (print == true) {
      std::cout << "==================== SIMULATION CONFIG ====================" << "\n";
      std::cout << "\tneighborhood_cutoff: " << settings.dist_max << "\n";
      std::cout << "\ttarget_cell_distance: " << settings.dist_target << "\n";
      std::cout << "\tinitial_cell_distance: " << settings.dist_initial << "\n";
      std::cout << "\tinput: " << settings.input_path << "\n";
      std::cout << "\toutput: " << settings.output_path << "\n";
      std::cout << "\ttarget_surface: " << settings.target_surface << "\n";
      std::cout << "\tembryo_adhesion: " << settings.adh_embryo << "\n";
      std::cout << "\tembryo_repulsion: " << settings.rep_embryo << "\n";
      std::cout << "\tserosa_adhesion: " << settings.adh_serosa << "\n";
      std::cout << "\tserosa_repulsion: " << settings.rep_serosa << "\n";
      std::cout << "\tsurface_attraction: " << settings.surface_attraction << "\n";
      std::cout << "\tdiffusion_rate: " << settings.diffusion_rate << "\n";
      std::cout << "\tcontraction_steps: " << settings.contraction_steps << "\n";
      std::cout << "\tdt: " << settings.dt << "\n";
      std::cout << "\trelaxation_steps: " << settings.relaxation_steps << "\n";
      std::cout << "\tcontraction_speed: " << settings.contraction_speed << "\n";
      std::cout << "\tresolution: " << settings.resolution << "\n";
      std::cout << "\tbuffer: " << settings.buffer << "\n";
      std::cout << "===========================================================" << std::endl;
    }

    return settings;
  }
};

#endif // TRIBOLIUM_SHARED_HPP
