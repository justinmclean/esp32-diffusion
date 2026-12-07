// Registers only the ESP-DL operators the butterfly network uses. ESP-DL's own
// ModuleCreator::register_dl_modules() registers all of them, which links in about
// 60 operators and their kernels. It is a weak symbol in the prebuilt library, so this
// strong definition replaces it and the linker drops the operators nothing uses.
// If the network gains an operator, add it here: dl::Model fails to load an unknown one.
#define register_dl_modules register_dl_modules_all
#include "dl_module_creator.hpp"
#undef register_dl_modules

using namespace dl::module;

void register_used_modules(ModuleCreator *self) asm("_ZN2dl6module13ModuleCreator19register_dl_modulesEv");

void register_used_modules(ModuleCreator *self) {
  static bool done = false;
  if (done) return;
  done = true;
  self->register_module("Conv", Conv::deserialize);
  self->register_module("Add", Add::deserialize);
  self->register_module("Concat", Concat::deserialize);
  self->register_module("Resize", Resize::deserialize);
  self->register_module("Swish", Swish::deserialize);
  self->register_module("RequantizeLinear", RequantizeLinear::deserialize);
}
