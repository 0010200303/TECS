#ifndef TRIBOLIUM_SIMULATION_HPP
#define TRIBOLIUM_SIMULATION_HPP

#include <algorithm>
#include <iostream>

#include "../../include/tecs.hpp"
#include "shared.hpp"

using namespace tecs;

struct SimulationConfig : public DefaultSimulationConfig {
  CONFIG_PAIR_FINDER(pair_finders::BinnedGabriel)
  CONFIG_COM_FIXER(com_fixers::NoComFixer)
  CONFIG_INTEGRATOR(integrators::Heun)
  CONFIG_FIELDS(
    (Vector, position),
    (Polarity, polarity)
  )
  RESOLVE_TECS_CONFIG()
};
EXTRACT_ALL_FROM_SIMULATION_CONFIG(SimulationConfig)



inline void print_cell_type_summary(const View<int>& cell_types) {
  const auto& host = cell_types.view_host();
  int counts[3] = {0, 0, 0};
  for (unsigned int i = 0; i < cell_types.get_active_count(); ++i) {
    const int type = host(i);
    if (type >= 0 && type < 3)
      counts[type] += 1;
  }
  std::cout << "cell types: embyro=" << counts[Embryo]
            << ", serosa=" << counts[Serosa]
            << ", anchor=" << counts[Anchor] << std::endl;
}

inline void start_simulation(const CLISettings& cli) {
  // hack to initiliaze Kokkos before simulation object is created
  (void)Simulation<SimulationConfig>::get_runtime_guard();

  // load surface
  io::HDF5_Reader surface_reader(cli.target_surface);
  const unsigned int surface_count = static_cast<unsigned int>(
    surface_reader.get_dataset_dimensions("POINTS")[0]
  );

  View<Vector> surface_positions("surface_positions", surface_count);
  View<Polarity> surface_normals("surface_normals", surface_count);
  surface_reader.read_dataset("POINTS", surface_positions);
  surface_reader.read_dataset("polarity", surface_normals);

  // create uniform grid
  constexpr Scalar surface_bin_size = Scalar(2.0);
  const auto surface_bounds = utils::get_bounds<Vector>(surface_positions);
  acceleration::Grid<Vector> surface_grid(
    surface_positions,
    surface_count,
    surface_bounds.min - Vector(cli.dist_max),
    surface_bounds.max + Vector(cli.dist_max),
    surface_bin_size
  );
  surface_grid.rebuild();

  // load initial cell population
  io::HDF5_Reader input_reader(cli.input_path);
  const unsigned int cell_count = static_cast<unsigned int>(
    input_reader.get_dataset_dimensions("POINTS")[0]
  );

  View<Vector> initial_positions("initial_positions", cell_count);
  input_reader.read_dataset("POINTS", initial_positions);
  const auto cell_bounds = utils::get_bounds<Vector>(initial_positions);

  Simulation<SimulationConfig>::Settings settings(cell_count, cli.output_path);
  settings.cutoff_distance = cli.dist_max;
  settings.pair_finder_settings.rebuild_every_n = 10;
  settings.pair_finder_settings.min_bounds = cell_bounds.min - Vector(cli.dist_max);
  settings.pair_finder_settings.max_bounds = cell_bounds.max + Vector(cli.dist_max);

  Simulation<SimulationConfig> sim(settings);

  auto& positions = sim.get_view<FIELD(Vector, position)>();
  auto& polarities = sim.get_view<FIELD(Polarity, polarity)>();

  positions.deep_copy(initial_positions);
  input_reader.read_dataset("polarity", polarities);

  View<int> cell_types("Cell_Type", cell_count);
  input_reader.read_dataset("Cell_Type", cell_types);
  cell_types.sync_host();
  print_cell_type_summary(cell_types);

  // additional stat tracking
  View<Scalar> surface_force("Surface_Force", cell_count);
  View<Scalar> target_dist("Target_Dist", cell_count);
  View<int> neighbor_count("Neighbor_Count", cell_count);
  View<Scalar> distances("Distances", cell_count * max_neighbors);

  surface_force.deep_copy(Scalar(0));
  target_dist.deep_copy(Scalar(0));
  neighbor_count.deep_copy(0);
  distances.deep_copy(Scalar(-1));

  // forces
  // copy cli settings in to local scope so lambdas capture by value
  const Scalar surface_attraction = Scalar(cli.surface_attraction);
  const Scalar diffusion_rate = Scalar(cli.diffusion_rate);
  const Scalar rep_embryo = Scalar(cli.rep_embryo);
  const Scalar adh_embryo = Scalar(cli.adh_embryo);
  const Scalar rep_serosa = Scalar(cli.rep_serosa);
  const Scalar adh_serosa = Scalar(cli.adh_serosa);
  const Scalar dt = Scalar(cli.dt);

  DeviceVar<Scalar> serosa_radius_var("serosa_radius");
  DeviceVar<Scalar> embryo_radius_var("embryo_radius");

  auto generic_force = GENERIC_FORCE(
      // reset the neighbour count
      neighbor_count(i) = 0;
      for (int k = 0; k < max_neighbors; ++k)
        distances(i * max_neighbors + k) = Scalar(-1);

      const int type_i = cell_types(i);
      target_dist(i) = (type_i == CellType::Embryo) ? Scalar(embryo_radius_var) : Scalar(serosa_radius_var);
      surface_force(i) = Scalar(0);

      // surface attraction to closest point
      Vector force{};
      const Vector xi = ctx.position.self;
      const int nearest = surface_grid.get_nearest_point_index(xi);
      if (nearest >= 0) {
        const Vector normal = surface_normals(nearest).to_vector3();
        const Scalar signed_distance = (xi - surface_positions(nearest)).dot(normal);
        force = Scalar(-1) * surface_attraction * signed_distance * normal;
        surface_force(i) = force.length();
      }

      // random diffusion
      if (type_i != CellType::Anchor) {
        force[0] += static_cast<Scalar>(rng.normal()) * diffusion_rate;
        force[1] += static_cast<Scalar>(rng.normal()) * diffusion_rate;
        force[2] += static_cast<Scalar>(rng.normal()) * diffusion_rate;
      }

      ctx.position.delta += force;
    )();

  auto relaxation_pairwise = PAIRWISE_FORCE(
    const int type_i = cell_types(i);

    const int slot = Kokkos::atomic_fetch_add(&neighbor_count(i), 1);
    if (slot < max_neighbors)
      distances(i * max_neighbors + slot) = distance;

    if (type_i == CellType::Anchor)
      return;

    const Scalar serosa_radius = Scalar(serosa_radius_var);
    ctx.position.delta += forces::PiecewiseLinear(
      displacement, distance, serosa_radius, serosa_radius, Scalar(1), Scalar(1)
    );
  )();

  auto contraction_pairwise = PAIRWISE_FORCE(
    const int type_i = cell_types(i);
    const int type_j = cell_types(j);

    const int slot = Kokkos::atomic_fetch_add(&neighbor_count(i), 1);
    if (slot < max_neighbors)
      distances(i * max_neighbors + slot) = distance;

    if (type_i == CellType::Anchor)
      return;

    if (type_j == CellType::Serosa || type_j == CellType::Anchor) {
      const Scalar serosa_radius = Scalar(serosa_radius_var);
      ctx.position.delta += forces::PiecewiseLinear(
        displacement, distance, serosa_radius, serosa_radius, rep_serosa, adh_serosa
      );
    }
    else {
      const Scalar embryo_radius = Scalar(embryo_radius_var);
      ctx.position.delta += forces::PiecewiseLinear(
        displacement, distance, embryo_radius, embryo_radius, rep_embryo, adh_embryo
      );
    }
  )();

  // initial relaxation
  Scalar dist_serosa = cli.dist_initial;
  const int total_relaxation_steps = cli.relaxation_steps + 100;

  std::cout << "initial relaxation of the cell population ("
            << total_relaxation_steps << " steps)" << std::endl;

  for (int step = 0; step < total_relaxation_steps; ++step) {
    serosa_radius_var = dist_serosa;
    embryo_radius_var = dist_serosa;
    sim.take_step(dt, generic_force, relaxation_pairwise);

    if (cli.calc_dist == true) {
      // recompute equilibrium distance
      neighbor_count.sync_host();
      distances.sync_host();

      const auto& neighbor_count_host = neighbor_count.view_host();
      const auto& distances_host = distances.view_host();

      Scalar mean_radius = Scalar(0);
      for (unsigned int cell = 0; cell < sim.get_agent_count(); ++cell) {
        const int neigh = std::min(neighbor_count_host(cell), max_neighbors);
        if (neigh <= 0)
          continue;

        Scalar radius = Scalar(0);
        for (int k = 0; k < neigh; ++k)
          radius += distances_host(cell * max_neighbors + k);

        mean_radius += radius / static_cast<Scalar>(neigh);
      }

      dist_serosa = mean_radius / static_cast<Scalar>(sim.get_agent_count());
    }
  }

  std::cout << "equilibrium (serosa) distance after relaxation: "
            << dist_serosa << std::endl;

  // initial output writing
  sim.write_static(cell_types);
  sim.write(0.0, neighbor_count, surface_force, target_dist);

  // contraction
  Scalar exponent = Scalar(0);
  const Scalar dist_target = cli.dist_target;
  const int relaxation_sub_steps = std::max(cli.buffer, 1);

  std::cout << "contraction: " << cli.contraction_steps << " frames, "
            << cli.resolution << " steps/frame, "
            << relaxation_sub_steps << " sub-steps/step" << std::endl;

  for (int step = 1; step <= cli.contraction_steps; ++step) {
    Scalar embryo_radius = dist_serosa;

    serosa_radius_var = dist_serosa;

    for (int _ = 0; _ < cli.resolution; ++_) {
      exponent += Scalar(cli.contraction_speed);
      embryo_radius = (dist_serosa - dist_target) * Kokkos::exp(-exponent) + dist_target;

      for (int relax = 0; relax < relaxation_sub_steps; ++relax) {
        embryo_radius_var = embryo_radius;
        sim.take_step(dt, generic_force, contraction_pairwise);
      }
    }

    std::cout << "  frame " << step << " / " << cli.contraction_steps
              << "  embryo target distance = " << embryo_radius << std::endl;

    sim.write(step * cli.dt, neighbor_count, surface_force, target_dist);
  }
}

#endif // TRIBOLIUM_SIMULATION_HPP
