#include "../../include/tecs.hpp"
#include "shared.hpp"
#include "simulation.hpp"

using namespace tecs;

int main(int argc, char* argv[]) {
  // get command line settings
  CLISettings settings = CLISettings::parse(argc, argv, true);
  if (settings.parsing_error == true)
    return 1;

  // execute simulation with command line settings
  start_simulation(settings);

  return 0;
}
