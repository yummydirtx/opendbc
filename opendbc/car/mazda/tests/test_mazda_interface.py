"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

CarInterface.get_params: what follows the EPS, what stays keyed on the model, the G46L
radar, and the interface's CAM_LANEINFO latch.
"""
import pytest

from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.can_definitions import CanData
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.mazda.fingerprints import FW_VERSIONS
from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.tests.conftest import CAM_LKAS, CAM_LANEINFO, CRZ_INFO, car_fw, car_interface, car_params, eps_fw, radar_fw, \
  reported_2021_cfw_fw
from opendbc.car.mazda.values import CAR, CFW_EPS_FW, DBC, G46L_RADAR_FW, LKAS_LIMITS, STEER_TO_ZERO_EPS_FW, STEER_TO_ZERO_PLATFORMS, \
  MazdaFlags, MazdaSafetyFlags

Ecu = structs.CarParams.Ecu

# The steer-to-zero EPS a swap donates, and a stock pre-2022 CX-5 EPS for contrast
SWAPPED_EPS_FW = b'KSD5-3210X-C-00\x00\x00\x00\x00\x00\x00\x00\x00\x00'
STOCK_CX5_EPS_FW = b'K319-3210X-A-00' + b'\x00' * 9
# The 2022 EPS hardware on firmware that keeps the 45 kph floor (THACO CX-5 2023), and a revision listed nowhere
LEGACY_FW_EPS = b'K319-3210X-B-00' + b'\x00' * 9
UNLISTED_EPS_FW = b'KSD5-3210X-D-00' + b'\x00' * 9

MIN_STEER_SPEED_STOCK_EPS = LKAS_LIMITS.DISABLE_SPEED * CV.KPH_TO_MS


# padded to the 24-byte fw field the UDS query returns; the padding length is
# load-bearing — a longer test padding once masked an exact-match miss
_g46l_stem = sorted(G46L_RADAR_FW)[0]
G46L_FW = _g46l_stem + b'\x00' * (24 - len(_g46l_stem))


# (candidate, EPS firmware) -> (steer-to-zero, alpha long offered)
EPS_PROJECTIONS = {
  "cx5_2022": (CAR.MAZDA_CX5_2022, None, True, True),
  "cx5_stock_eps": (CAR.MAZDA_CX5, STOCK_CX5_EPS_FW, False, True),
  "cx5_no_fw": (CAR.MAZDA_CX5, None, False, True),
  "cx5_swapped_eps": (CAR.MAZDA_CX5, SWAPPED_EPS_FW, True, True),
  "cx5_legacy_fw": (CAR.MAZDA_CX5, LEGACY_FW_EPS, False, True),
  "cx9_2021": (CAR.MAZDA_CX9_2021, None, False, False),
  "cx9_2021_stock_eps": (CAR.MAZDA_CX9_2021, b'TC3M-3210X-A-00' + b'\x00' * 9, False, False),
  "cx9": (CAR.MAZDA_CX9, None, False, False),
  "mazda3": (CAR.MAZDA_3, None, False, False),
  "mazda6": (CAR.MAZDA_6, None, False, False),
  # No radar bus is claimed and these cases have no firmware or CAN evidence of MRCC.
  "ke": (CAR.MAZDA_CX5_KE, None, False, False),
  "ke_swapped_eps": (CAR.MAZDA_CX5_KE, SWAPPED_EPS_FW, True, False),
  # the THACO CX-5 2023, and a forced 2022 fingerprint on an EPS the port has not listed: the
  # visible degradation is the 45 kph floor with its banner, not a silent latch
  "cx5_2022_legacy_fw": (CAR.MAZDA_CX5_2022, LEGACY_FW_EPS, False, True),
  "cx5_2022_unlisted_eps": (CAR.MAZDA_CX5_2022, UNLISTED_EPS_FW, False, True),
  "cx5_2022_older_platform_eps": (CAR.MAZDA_CX5_2022, STOCK_CX5_EPS_FW, False, True),
}


class TestMazdaEps:
  """What follows the EPS. Every gen1 Mazda EPS is the same hardware, so the measured envelope,
  the panda's matching limits, the 0.14 s actuator delay and lateral itself go with every car.
  The steer-to-zero firmware removes the 45 kph floor and changes the non-delivery latch.
  A swap carries those steering behaviors into an older body. An unread EPS
  (docs, a failed query) falls back to the platform. Everything keyed on the radar, camera or
  vehicle dynamics stays keyed on the model.
  """

  @pytest.mark.parametrize("alpha_long", [False, True], ids=["stock_long", "alpha_long"])
  @pytest.mark.parametrize("name", EPS_PROJECTIONS)
  def test_projection(self, name, alpha_long):
    candidate, fw, steer_to_zero, alpha_offered = EPS_PROJECTIONS[name]
    CP = car_params(candidate, car_fw=eps_fw(fw) if fw else None, alpha_long=alpha_long)
    assert not CP.dashcamOnly
    assert CP.steerActuatorDelay == pytest.approx(0.14, abs=5e-8)
    assert CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.EPS_HW.value
    assert bool(CP.flags & MazdaFlags.STEER_TO_ZERO_EPS) == steer_to_zero
    assert bool(CP.flags & MazdaFlags.LEGACY_FW_EPS) == (not steer_to_zero)
    assert CP.minSteerSpeed == (0 if steer_to_zero else pytest.approx(MIN_STEER_SPEED_STOCK_EPS, abs=5e-8))
    assert CP.alphaLongitudinalAvailable == alpha_offered
    assert CP.openpilotLongitudinalControl == (alpha_long and alpha_offered)
    assert bool(CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.RADAR_RACE.value) == CP.openpilotLongitudinalControl
    # the radar race keeps the radar alive, so both modes read its tracks wherever the platform has them
    assert CP.radarUnavailable == (Bus.radar not in DBC[candidate])
    # stock MRCC owns engagement in both modes
    assert CP.pcmCruise

  @pytest.mark.parametrize("candidate", list(CAR))
  @pytest.mark.parametrize("swapped", [False, True], ids=["stock", "swapped_eps"])
  def test_every_platform(self, candidate, swapped):
    # Without radar detection evidence, Alpha Longitudinal uses the platform's radar claim.
    # Platforms outside the CX-5 still require a steer-to-zero EPS.
    CP = car_params(candidate, car_fw=eps_fw(SWAPPED_EPS_FW) if swapped else None, alpha_long=True)
    assert not CP.dashcamOnly
    assert CP.flags & MazdaFlags.EPS_HW
    assert CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.EPS_HW.value
    expected = (candidate == CAR.MAZDA_CX5 or candidate in STEER_TO_ZERO_PLATFORMS or swapped) and Bus.radar in DBC[candidate]
    assert CP.alphaLongitudinalAvailable == expected
    assert bool(CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.RADAR_RACE.value) == expected

  @pytest.mark.parametrize("alpha_long", [False, True], ids=["stock_long", "alpha_long"])
  def test_2021_cx5_with_cfw_swap_uses_stock_donor_torque_configuration(self, alpha_long):
    # CarParamsCache supplies readers when card starts again during the same boot.
    cached_params = structs.CarParams()
    cached_params.carFw = eps_fw(CFW_EPS_FW)
    with structs.CarParams.from_bytes(cached_params.to_bytes()) as cached:
      cfw = car_params(CAR.MAZDA_CX5, car_fw=list(cached.carFw), alpha_long=alpha_long)
      assert cached.carFw[0].fwVersion == CFW_EPS_FW

    stock = car_params(CAR.MAZDA_CX5, car_fw=eps_fw(SWAPPED_EPS_FW), alpha_long=alpha_long)
    assert cfw.to_dict() == stock.to_dict()
    assert cfw.steerControlType == structs.CarParams.SteerControlType.torque
    assert cfw.lateralTuning.which() == 'torque'
    assert cfw.flags & MazdaFlags.STEER_TO_ZERO_EPS
    assert not cfw.dashcamOnly
    assert cfw.alphaLongitudinalAvailable
    assert cfw.openpilotLongitudinalControl == alpha_long

  def test_unknown_modified_eps_is_dashcam_only(self):
    unknown_cfw = UNLISTED_EPS_FW.replace(b'-', b'+')
    CP = car_params(CAR.MAZDA_CX5, car_fw=eps_fw(unknown_cfw), alpha_long=True)
    assert CP.dashcamOnly
    assert not CP.alphaLongitudinalAvailable
    assert not CP.openpilotLongitudinalControl
    assert not CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.RADAR_RACE.value

  @pytest.mark.parametrize("alpha_long", [False, True])
  def test_reported_2021_cfw_keeps_torque_and_px2g_hold(self, alpha_long):
    cached_params = structs.CarParams()
    cached_params.carFw = reported_2021_cfw_fw()
    with structs.CarParams.from_bytes(cached_params.to_bytes()) as cached:
      CP = car_params(CAR.MAZDA_CX5, car_fw=list(cached.carFw), alpha_long=alpha_long)
    assert CP.steerControlType == structs.CarParams.SteerControlType.torque
    assert CP.lateralTuning.which() == 'torque'
    assert CP.flags & MazdaFlags.STEER_TO_ZERO_EPS
    assert not CP.flags & MazdaFlags.LEGACY_FW_EPS
    assert not CP.dashcamOnly
    assert CP.alphaLongitudinalAvailable
    assert CP.openpilotLongitudinalControl == alpha_long
    safety = CP.safetyConfigs[0].safetyParam
    assert bool(safety & MazdaSafetyFlags.RADAR_RACE) == alpha_long
    assert bool(safety & MazdaSafetyFlags.PCM_HOLD) == alpha_long

  def test_swapped_eps_keeps_the_real_vehicle_specs(self):
    # EPS detection must not replace the chassis-specific physical parameters. steerRatio
    # no longer separates the platforms: the pre-2022 racks run the 2022's 18.1 too.
    swapped = car_params(CAR.MAZDA_CX5, car_fw=eps_fw(SWAPPED_EPS_FW))
    stock = car_params(CAR.MAZDA_CX5)
    assert swapped.wheelbase == stock.wheelbase
    assert swapped.tireStiffnessFactor == stock.tireStiffnessFactor

  @pytest.mark.parametrize("candidate", [CAR.MAZDA_CX5_KE, CAR.MAZDA_CX5, CAR.MAZDA_CX9, CAR.MAZDA_3, CAR.MAZDA_6])
  def test_docs_are_generated_without_firmware(self, candidate):
    # car_fw is empty in docs mode, and the car picker consumes docs mode: every platform must
    # stay selectable there.
    CP = CarInterface.get_params(candidate, gen_empty_fingerprint(), [], alpha_long=False, is_release=False, docs=True)
    assert not CP.dashcamOnly

  def test_legacy_firmware_is_listed_for_the_2022_body_only(self):
    assert LEGACY_FW_EPS in FW_VERSIONS[CAR.MAZDA_CX5_2022][(Ecu.eps, 0x730, None)]
    assert LEGACY_FW_EPS not in STEER_TO_ZERO_EPS_FW
    listed = {fw for c in STEER_TO_ZERO_PLATFORMS for fw in FW_VERSIONS[c][(Ecu.eps, 0x730, None)]}
    assert listed == STEER_TO_ZERO_EPS_FW | {LEGACY_FW_EPS}
    assert LEGACY_FW_EPS not in FW_VERSIONS[CAR.MAZDA_CX8_2023][(Ecu.eps, 0x730, None)]


class TestForeignRadar:
  """The G46L is the one radar known never to publish 0x361-0x366 on bus 0.

  A carried-forward platform bundle can claim a radar bus the physical car cannot fill;
  parsing that bus would starve radarTracks behind a parser that never goes valid. The
  G46L gets the vision-only path. Alpha Longitudinal can use its live CRZ_INFO.
  Every other radar keeps the platform's
  word, so an unlisted newer revision of a working radar loses nothing.
  """

  def test_g46l_runs_vision_only_behind_a_radar_claim(self):
    # the support-ticket car: a 2016 KE body with the swapped 2022 EPS, forced to the
    # CX-5 2022 platform by a carried-forward bundle. The G46L answers the fw query but
    # never sends 0x361-0x366, so parsing its bus would starve radarTracks forever
    CP = car_params(CAR.MAZDA_CX5_2022, car_fw=[radar_fw(G46L_FW)])
    assert CP.radarUnavailable
    assert CP.alphaLongitudinalAvailable
    assert CP.flags & MazdaFlags.G46L_RADAR

  @pytest.mark.parametrize("eps", [None, SWAPPED_EPS_FW, CFW_EPS_FW], ids=["legacy", "stock_swap", "cfw_swap"])
  def test_g46l_unlocks_alpha_long_on_the_ke_without_radar_tracks(self, eps):
    fw = (eps_fw(eps) if eps else []) + [radar_fw(G46L_FW)]
    CP = car_params(CAR.MAZDA_CX5_KE, car_fw=fw, alpha_long=True)
    assert CP.radarUnavailable
    assert not CP.dashcamOnly
    assert CP.alphaLongitudinalAvailable
    assert CP.openpilotLongitudinalControl
    assert bool(CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.RADAR_RACE.value)
    assert CP.minSteerSpeed == (0 if eps else pytest.approx(MIN_STEER_SPEED_STOCK_EPS, abs=5e-8))

  @pytest.mark.parametrize("bus, length, available", [(0, 8, True), (0, 7, False), (2, 8, False)])
  def test_ke_uses_the_live_radar_command_when_radar_firmware_is_unavailable(self, bus, length, available):
    fingerprint = gen_empty_fingerprint()
    fingerprint[bus][CRZ_INFO] = length
    CP = CarInterface.get_params(CAR.MAZDA_CX5_KE, fingerprint, [], alpha_long=True, is_release=False, docs=False)
    assert CP.radarUnavailable
    assert CP.alphaLongitudinalAvailable == available
    assert CP.openpilotLongitudinalControl == available
    assert bool(CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.RADAR_RACE.value) == available
    assert CP.minSteerSpeed == pytest.approx(MIN_STEER_SPEED_STOCK_EPS, abs=5e-8)

  def test_pcm_hold_unless_the_pcm_is_a_known_denso(self):
    # the race holds the bus over the PCM's reads on every PCM but a known Denso part, which checks
    # every frame: an unknown or unread PCM must not race without the hold
    def engine_fw(part):
      return [car_fw(Ecu.engine, 0x7e0, part + b'\x00' * 16)]
    for part, hold in ((b'PW8G-188K2-A', False), (b'PX2G-188K2-H', True), (b'PX2H-188K2-H', True), (None, True)):
      fw = eps_fw(SWAPPED_EPS_FW) + (engine_fw(part) if part else [])
      CP = car_params(CAR.MAZDA_CX5_2022, car_fw=fw, alpha_long=True)
      assert CP.openpilotLongitudinalControl
      assert bool(CP.safetyConfigs[0].safetyParam & MazdaSafetyFlags.PCM_HOLD.value) == hold, part
    # without alpha long nothing races, so nothing holds
    stock = car_params(CAR.MAZDA_CX5_2022, car_fw=eps_fw(SWAPPED_EPS_FW) + engine_fw(b'PX2G-188K2-H'))
    assert not stock.safetyConfigs[0].safetyParam & MazdaSafetyFlags.PCM_HOLD.value

  def test_an_unknown_radar_keeps_the_stock_parse_path(self):
    # an unlisted newer revision of a working radar must not silently lose its tracks:
    # only the G46L is known not to publish them, so everything else keeps the claim
    unknown = [radar_fw(b'KK00-67X00-A' + b'\x00' * 16)]
    claiming = car_params(CAR.MAZDA_CX5_2022, car_fw=unknown)
    assert not claiming.radarUnavailable
    assert claiming.alphaLongitudinalAvailable

    non_claiming = car_params(CAR.MAZDA_CX5_KE, car_fw=eps_fw(SWAPPED_EPS_FW) + unknown, alpha_long=True)
    assert non_claiming.radarUnavailable
    assert not non_claiming.alphaLongitudinalAvailable
    assert not non_claiming.openpilotLongitudinalControl

  def test_silent_radar_keeps_the_platform_claim(self):
    # a fw query that never reached the radar must not flip a claiming platform into
    # vision-only
    CP = car_params(CAR.MAZDA_CX5_2022, car_fw=eps_fw(SWAPPED_EPS_FW))
    assert not CP.radarUnavailable

  def test_g46l_flag_bit_is_unshared(self):
    # single-bit members sharing the G46L bit must be its own flag alone: the rebase onto
    # the danger-unstable promotion once left LEGACY_FW_EPS and G46L_RADAR both on bit 4,
    # and every legacy-firmware car read as carrying the G46L dialect
    sharers = [m.name for m in MazdaFlags if m.value & MazdaFlags.G46L_RADAR and bin(m.value).count('1') == 1]
    assert sharers == ['G46L_RADAR']

  def test_the_platforms_own_radar_fw_stays_parsed(self):
    # only the G46L set disables parsing: the CX-5 2022's own radar firmware must keep
    # the track path
    own_fw = sorted(FW_VERSIONS[CAR.MAZDA_CX5_2022][(Ecu.fwdRadar, 0x764, None)])[0]
    CP = car_params(CAR.MAZDA_CX5_2022, car_fw=[radar_fw(own_fw)])
    assert not CP.radarUnavailable
    assert CP.alphaLongitudinalAvailable
    assert not CP.flags & MazdaFlags.G46L_RADAR


class TestCamLaneinfoLatch:
  """CI.update() latches the camera's raw CAM_LANEINFO frame, so it must accept every shape callers pass."""

  LANEINFO_IDLE = bytes.fromhex("4201000000001040")

  def test_bare_tuple_from_the_model_tests(self):
    ci = car_interface(alpha_long=False)
    ci.update((0, [CanData(CAM_LANEINFO, self.LANEINFO_IDLE, 2)]))
    assert ci.CS.cam_laneinfo_raw == self.LANEINFO_IDLE
    assert ci.CS.cam_laneinfo_stale_frames == 0

  def test_tuple_list_from_card(self):
    ci = car_interface(alpha_long=False)
    ci.update([(0, [(CAM_LANEINFO, self.LANEINFO_IDLE, 2)])])
    assert ci.CS.cam_laneinfo_raw == self.LANEINFO_IDLE
    assert ci.CS.cam_laneinfo_stale_frames == 0

  def test_silent_cycle_keeps_the_last_payload_and_grows_stale(self):
    ci = car_interface(alpha_long=False)
    ci.update([(0, [(CAM_LANEINFO, self.LANEINFO_IDLE, 2)])])
    ci.update([(1, [(CAM_LKAS, b"\x00" * 8, 2)])])
    assert ci.CS.cam_laneinfo_raw == self.LANEINFO_IDLE
    assert ci.CS.cam_laneinfo_stale_frames == 1
