#include <config_io.hpp>
#include <enclosure.hpp>
#include <progargs.hpp>

#include "particle_system.hpp"

#include <tbb/global_control.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

  std::optional<std::string> environment_value(char const * name) {
    char const * value = std::getenv(name);
    if (value == nullptr or value[0] == '\0') { return std::nullopt; }
    return std::string{value};
  }

  std::size_t positive_size(std::string const & name, std::string const & value) {
    std::size_t consumed = 0;
    std::size_t result   = 0;
    try {
      result = std::stoull(value, &consumed);
    } catch (...) {
      throw std::invalid_argument{"Invalid value for " + name + ": " + value};
    }
    if (consumed != value.size() or result == 0) {
      throw std::invalid_argument{"Invalid value for " + name + ": " + value};
    }
    return result;
  }

  pargrav::partitioner parse_partitioner(std::string const & value) {
    if (value == "simple") { return pargrav::partitioner::simple; }
    if (value == "static") { return pargrav::partitioner::static_; }
    if (value == "auto") { return pargrav::partitioner::auto_; }
    throw std::invalid_argument{"Invalid partitioner: " + value +
                                " (expected simple, static, or auto)"};
  }

  struct run_config {
    std::optional<std::size_t> threads;
    pargrav::parallel_config parallel;
  };

  run_config parse_run_config(std::span<std::string const> args) {
    run_config result{};

    if (auto value = environment_value("PARGRAV_THREADS")) {
      result.threads = positive_size("threads", *value);
    }
    if (auto value = environment_value("PARGRAV_PARTITIONER")) {
      result.parallel.work_division = parse_partitioner(*value);
    }
    if (auto value = environment_value("PARGRAV_GRAIN")) {
      result.parallel.grain_size = positive_size("grain", *value);
    }

    std::size_t positional_index = 0;
    for (std::size_t i = 0; i < args.size(); ++i) {
      std::string_view const arg = args[i];
      if (not arg.starts_with("--")) {
        if (positional_index == 0) {
          result.threads = positive_size("threads", std::string{arg});
        } else if (positional_index == 1) {
          result.parallel.work_division = parse_partitioner(std::string{arg});
        } else if (positional_index == 2) {
          result.parallel.grain_size = positive_size("grain", std::string{arg});
        }
        ++positional_index;
        continue;
      }
      if (arg == "--threads" or arg == "--tbb-threads") {
        if (++i >= args.size()) { throw std::invalid_argument{"Missing value for --threads"}; }
        result.threads = positive_size("threads", std::string{args[i]});
      } else if (arg == "--partitioner") {
        if (++i >= args.size()) { throw std::invalid_argument{"Missing value for --partitioner"}; }
        result.parallel.work_division = parse_partitioner(args[i]);
      } else if (arg == "--grain") {
        if (++i >= args.size()) { throw std::invalid_argument{"Missing value for --grain"}; }
        result.parallel.grain_size = positive_size("grain", args[i]);
      } else if (arg.starts_with("--threads=")) {
        result.threads = positive_size("threads", std::string{arg.substr(10)});
      } else if (arg.starts_with("--partitioner=")) {
        result.parallel.work_division =
            parse_partitioner(std::string{arg.substr(14)});
      } else if (arg.starts_with("--grain=")) {
        result.parallel.grain_size = positive_size("grain", std::string{arg.substr(8)});
      }
    }
    return result;
  }

}  // namespace

int main(int argc, char ** argv) try {
  std::span<char *> raw_args{argv, static_cast<std::size_t>(argc)};
  std::vector<std::string> args;
  args.reserve(raw_args.size());

  std::vector<std::string> core_args;
  std::vector<std::string> extra_args;
  for (std::size_t i = 0; i < raw_args.size(); ++i) {
    std::string arg{raw_args[i]};
    args.push_back(arg);
    if (i < 5) { core_args.push_back(arg); }
    if (i >= 5) { extra_args.push_back(arg); }
  }

  common::program_arguments const progargs{core_args};
  run_config const run_config =
      parse_run_config(std::span<std::string const>{extra_args});

  std::optional<tbb::global_control> thread_limit;
  if (run_config.threads) {
    thread_limit.emplace(tbb::global_control::max_allowed_parallelism,
                         static_cast<int>(*run_config.threads));
  }

  common::enclosure const box{.width = progargs.width(), .height = progargs.height()};
  pargrav::particle_system system{box, common::load_particles("input/input.txt", box)};

  system.resolve_collisions();
  system.save("init_config.txt", progargs.time_step());
  system.simulate(progargs.num_iterations(), progargs.time_step(), run_config.parallel);
  system.save("final_config.txt", progargs.time_step());

  return EXIT_SUCCESS;
} catch (std::exception const & e) {
  std::cerr << "pargrav: " << e.what() << '\n';
  return EXIT_FAILURE;
} catch (...) {
  std::cerr << "pargrav: Unknown exception\n";
  return EXIT_FAILURE;
}
