#include "particle_system.hpp"

#include <config_io.hpp>
#include <physics.hpp>

#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>

#include <format>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace pargrav {

  particle_system::particle_system(common::enclosure const & box,
                                   std::vector<common::particle> const & particles)
      : box_{box} {
    bodies_.reserve(particles.size());
    for (auto const & particle : particles) {
      bodies_.push_back({.state = particle, .acceleration = {0.0, 0.0}});
    }
  }

  void particle_system::resolve_collisions() {
    auto first = bodies_.begin();
    while (first != bodies_.end()) {
      bool first_absorbed = false;
      auto second         = std::next(first);
      while (second != bodies_.end() and not first_absorbed) {
        if (not common::collide(first->state.position, first->state.radius,
                                second->state.position, second->state.radius)) {
          ++second;
        } else if (common::absorbs(common::key_of(first->state),
                                   common::key_of(second->state))) {
          first->state = common::merge(first->state, second->state);
          second       = bodies_.erase(second);
        } else {
          second->state  = common::merge(second->state, first->state);
          first          = bodies_.erase(first);
          first_absorbed = true;
        }
      }
      if (not first_absorbed) { ++first; }
    }
  }

  void particle_system::step(double time_step, parallel_config const & config) {
    compute_accelerations(config);
    move(time_step, config);
    resolve_collisions();
  }

  void particle_system::simulate(std::size_t num_iterations, double time_step,
                                 parallel_config const & config) {
    for (std::size_t iteration = 0; iteration < num_iterations; ++iteration) {
      step(time_step, config);
    }
  }

  void particle_system::write(std::ostream & output, double time_step) const {
    common::write_header(output, box_, time_step, bodies_.size());
    for (auto const & body : bodies_) { common::write_particle(output, body.state); }
  }

  void particle_system::save(std::filesystem::path const & path, double time_step) const {
    std::ofstream output{path};
    if (not output) {
      throw std::runtime_error{std::format("Cannot open output file: {}", path.string())};
    }
    write(output, time_step);
    if (not output) {
      throw std::runtime_error{std::format("Error writing output file: {}", path.string())};
    }
  }

  namespace {

    template <typename Partitioner, typename Operation>
    void for_bodies(std::vector<body> & bodies, std::size_t grain_size,
                    Partitioner const & partitioner, Operation && operation) {
      tbb::parallel_for(tbb::blocked_range<std::size_t>{0, bodies.size(), grain_size},
                        [&](tbb::blocked_range<std::size_t> const & range) {
                          for (std::size_t i = range.begin(); i != range.end(); ++i) {
                            operation(bodies[i], i);
                          }
                        },
                        partitioner);
    }

  }  // namespace

  void particle_system::compute_accelerations(parallel_config const & config) {
    auto operation = [this](body & current, std::size_t i) {
      current.acceleration = {0.0, 0.0};
      for (std::size_t j = 0; j < bodies_.size(); ++j) {
        if (i == j) { continue; }
        common::point const force = common::gravitational_force(
            current.state.mass, bodies_[j].state.mass,
            bodies_[j].state.position - current.state.position);
        current.acceleration = current.acceleration + force;
      }
      current.acceleration =
          common::acceleration(current.acceleration, current.state.mass);
    };

    switch (config.work_division) {
    case partitioner::simple:
      for_bodies(bodies_, config.grain_size, tbb::simple_partitioner{}, operation);
      break;
    case partitioner::static_:
      for_bodies(bodies_, config.grain_size, tbb::static_partitioner{}, operation);
      break;
    case partitioner::auto_:
      for_bodies(bodies_, config.grain_size, tbb::auto_partitioner{}, operation);
      break;
    }
  }

  void particle_system::move(double time_step, parallel_config const & config) {
    auto operation = [this, time_step](body & current, std::size_t) {
      current.state.velocity =
          common::update_velocity(current.state.velocity, current.acceleration, time_step);
      current.state.position =
          common::update_position(current.state.position, current.state.velocity, time_step);
      common::rebound(current.state, box_);
    };

    switch (config.work_division) {
    case partitioner::simple:
      for_bodies(bodies_, config.grain_size, tbb::simple_partitioner{}, operation);
      break;
    case partitioner::static_:
      for_bodies(bodies_, config.grain_size, tbb::static_partitioner{}, operation);
      break;
    case partitioner::auto_:
      for_bodies(bodies_, config.grain_size, tbb::auto_partitioner{}, operation);
      break;
    }
  }

}  // namespace pargrav
