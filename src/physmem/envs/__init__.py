"""v2 industrial environments (agent ENVS). See docs/ENVS.md.

    from physmem.envs import make_env, FAMILIES
    env = make_env("bin_clearing")
    ev = env.reset(TaskSpec("bin_clearing", "bulk", seed=0, robot="probe", split="train"))
    out = env.execute(env.scripted())
"""
from __future__ import annotations

import importlib

# environment version, recorded in every generation manifest. envs-r2: tranches 1-3 of the large run;
# envs-r3: conveyor sorted-item memory, stiff pad pairs, payload-aware depalletize + 'handover' flag, slick
# cartons, mobile lower bench, light-parts station (small_parts_pick, small_peg_insert).
# envs-r4: fragile parts (hidden crush limits, pad-squeeze damage, solved() = success and no damage), snapshot /
# restore / set_hidden / resimulate, bin_clearing 3-6 parts, singulation bounded work area, peg cycle-time limit.
# envs-r5 (dev): peg spiral time cost + dent limit, pouch squeeze limit, singulation pick option + cycle limit,
# shelf_restock (mobile aisle with move_base), generator flushes buffers on SIGTERM.
# envs-r6: site dressing (params["dressing"] = "site", envs/dressing.py) after the TalOS warehouse.
# envs-v3: new domains (cable, cloth, pour, granular dose, stacking, G1 terrain, handover); older families unchanged.
ENV_VERSION = "envs-v3"

_REG = {
    "bin_clearing": ("families_bulk", "BinClearing"),
    "singulation": ("families_bulk", "Singulation"),
    "bulk_sweep": ("families_bulk", "BulkSweep"),
    "peg_insert": ("families_fine", "PegInsert"),
    "connector_insert": ("families_fine", "ConnectorInsert"),
    "tool_return": ("families_fine", "ToolReturn"),
    "fixture_place": ("families_fine", "FixturePlace"),
    "kitting_pocket": ("families_fine", "KittingPocket"),
    "drawer_open": ("families_fine", "DrawerOpen"),
    "door_open": ("families_fine", "DoorOpen"),
    "depalletize": ("families_logistics", "Depalletize"),
    "conveyor_sort": ("families_logistics", "ConveyorSort"),
    "tote_transfer": ("families_logistics", "ToteTransfer"),
    "pouch_transfer": ("families_logistics", "PouchTransfer"),
    "twist_lock": ("families_extra", "TwistLock"),
    "machine_tending": ("families_extra", "MachineTending"),
    "small_parts_pick": ("families_extra", "SmallPartsPick"),
    "small_peg_insert": ("families_extra", "SmallPegInsert"),
    "shelf_restock": ("families_extra", "ShelfRestock"),
    "tight_insert": ("families_fine_motor", "TightInsert"),         # envs-r7 fine motor
    "fastener_pick": ("families_fine_motor", "FastenerPick"),       # envs-r7 fine motor
    # envs-v3 (agent ENVS-V3): new physical domains for the V3 general model (docs/ENVS.md "envs-v3")
    "pour": ("families_v3_media", "Pour"),
    "granular_dose": ("families_v3_media", "GranularDose"),
    "cloth_fold": ("families_v3_deform", "ClothFold"),
    "cable_route": ("families_v3_deform", "CableRoute"),
    "stack_overhang": ("families_v3_rigid", "StackOverhang"),
    "handover": ("families_v3_rigid", "Handover"),
    "g1_push_terrain": ("families_v3_g1", "G1PushTerrain"),
    # SOTA 2026 dexterous humanoid electronics, handheld-tool & surgical manipulation
    "pcb_ffc_zif": ("families_dexterous", "PcbFfcZif"),
    "handheld_tweezer_smd": ("families_dexterous", "HandheldTweezerSmd"),
    "handheld_driver_screw": ("families_dexterous", "HandheldDriverScrew"),
    "surgical_tissue_suture": ("families_dexterous", "SurgicalTissueSuture"),
    # Tier-2 2027 ultra-precision (100 um SMT solder, wafer die bond), micro-harness & ISO/TS 15066 HRC safety
    "smt_micro_solder": ("families_frontier", "SmtMicroSolder"),
    "wafer_die_bond": ("families_frontier", "WaferDieBond"),
    "micro_wire_harness": ("families_frontier", "MicroWireHarness"),
    "hrc_shared_assembly": ("families_frontier", "HrcSharedAssembly"),
    # Tier-3 2027 50 um active photonic alignment & bimanual Unitree G1 cable-tie cinching
    "micro_optical_align": ("families_tier3", "MicroOpticalAlign"),
    "bimanual_cable_cinch": ("families_tier3", "BimanualCableCinch"),
    # Tier-4 2027 25 um thermal-drift MEMS interferometry & bimanual G1 tactile handoff under blackout
    "nano_piezo_align": ("families_tier4", "NanoPiezoAlign"),
    "dual_arm_handoff_fault": ("families_tier4", "DualArmHandoffFault"),
    # Tier-5 2027 10 um closed-loop thermal-shock nanomanipulation & atraumatic surgical suture tensioning
    "sub10um_thermal_shock": ("families_tier5", "Sub10umThermalShock"),
    "deformable_suture_tension": ("families_tier5", "DeformableSutureTension"),
    # Tier-6 2027 5 um semiconductor wafer probe-card contact & bimanual G1 thermal+tweezer PCB rework
    "sub5um_wafer_probe_card": ("families_tier6", "Sub5umWaferProbeCard"),
    "bimanual_pcb_rework": ("families_tier6", "BimanualPcbRework"),
    # Tier-7 2027 non-Newtonian viscous micro-dispensing & sub-2 um piezo-flexure nanopositioning
    "viscous_micro_dispense": ("families_tier7", "ViscousMicroDispense"),
    "sub2um_piezo_flexure": ("families_tier7", "Sub2umPiezoFlexure"),
    # Tier-8 2027 800 nm optical lithography alignment & floating-base Unitree G1 WBC loco-manipulation
    "sub1um_optical_litho": ("families_tier8", "Sub1umOpticalLitho"),
    "g1_floating_loco_manip": ("families_tier8", "G1FloatingLocoManip"),
    # Tier-9 2027 250 nm atomic-force cantilever positioning & bimanual compliant membrane alignment
    "sub250nm_atomic_afm": ("families_tier9", "Sub250nmAtomicAfm"),
    "bimanual_membrane_drape": ("families_tier9", "BimanualMembraneDrape"),
    # Tier-10 2027 100 nm quantum optical-cavity interferometry & coordinated dual-arm physical-memory handover
    "sub100nm_quantum_interfero": ("families_tier10", "Sub100nmQuantumInterfero"),
    "dual_arm_handover_assembly": ("families_tier10", "DualArmHandoverAssembly"),
    # Tier-11 2027 50 nm sub-diffraction EUV nano-stage & holonomic mobile-base multi-station handover
    "sub50nm_euv_nanostage": ("families_tier11", "Sub50nmEuvNanostage"),
    "mobile_base_station_handover": ("families_tier11", "MobileBaseStationHandover"),
}

FAMILIES = tuple(_REG)


def family_class(name):
    mod, cls = _REG[name]
    return getattr(importlib.import_module(f".{mod}", __name__), cls)


def make_env(family, robot_factory=None):
    return family_class(family)(robot_factory=robot_factory)


def register(name, module, cls):
    _REG[name] = (module, cls)
