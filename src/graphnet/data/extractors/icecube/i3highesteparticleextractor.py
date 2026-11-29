"""Extract the highest energy particle in the event."""

from typing import Dict, Any, TYPE_CHECKING, Tuple, Union, List, Optional


from .i3extractor import I3Extractor
from .utilities.gcd_hull import GCD_hull
from .utilities.containments import track_containment

import numpy as np

from graphnet.utilities.imports import has_icecube_package
from graphnet.data.extractors.icecube.utilities.containments import (
    GN_containment_types,
)

if has_icecube_package() or TYPE_CHECKING:
    from icecube import (
        icetray,
        dataclasses,
        MuonGun,
        simclasses,
    )  # pyright: reportMissingImports=false


class I3HighestEparticleExtractor(I3Extractor):
    """Extract the highest energy particle in the event."""

    def __init__(
        self,
        hull: GCD_hull,
        numu_starting_hull: Optional[GCD_hull] = None,
        mctree: str = "I3MCTree",
        mmctracklist: str = "MMCTrackList",
        extractor_name: str = "HighestEInVolumeParticle",
        daughters: bool = False,
        min_e: float = 5,
        **kwargs: Any,
    ):
        """Initialize the extractor.

        Args:
            hull: GCD_hull object
            numu_starting_hull: GCD_hull object used to decide whether CC
                                events (InteractionType 1) are starting.
                                If None, `hull` is used.
            mctree: Name of the MCTree object.
            mmctracklist: Name of the MMCTrackList object.
            extractor_name: Name of the extractor.
            daughters: forces the extractor to only consider daughters
                       of the primary particle.
            min_e: minimum energy for a particle to be considered,
                     default is 5.
            **kwargs: Additional keyword arguments for I3Extractors.
        """
        # Member variable(s)
        self.hull = hull
        self.numu_starting_hull = numu_starting_hull
        self.mctree = mctree
        self.mmctracklist = mmctracklist
        self.daughters = daughters
        self.min_e = min_e
        # Base class constructor
        super().__init__(extractor_name=extractor_name, **kwargs)

    def __call__(self, frame: "icetray.I3Frame") -> Dict[str, Any]:
        """Extract the highest energy particle in the event.

        If the extraction fails for an event (e.g. corrupt MCTree or
        MMCTrackList in a specific file), a padded output is returned
        instead of raising.
        """
        try:
            return self._extract(frame)
        except Exception as e:
            try:
                hdr = frame["I3EventHeader"]
            except Exception:
                hdr = "unknown event"
            self.warning(
                f"{self._extractor_name} extraction failed for {hdr}: "
                f"{type(e).__name__}: {e}. Padding output."
            )
            return self._padded_output()

    def _padded_output(self) -> Dict[str, Any]:
        """Output with all keys padded, used when extraction fails."""
        numeric_keys = [
            "e_fraction",
            "distance",
            "e_on_entrance",
            "e_on_entrance_adjusted",
            "zenith",
            "azimuth",
            "dir_x",
            "dir_y",
            "dir_z",
            "pos_x",
            "pos_y",
            "pos_z",
            "time",
            "length",
            "visible_length",
            "visible_length_adjusted",
            "trackness",
            "containment",
            "interaction_shape",
        ]
        # Same convention as the success path: -1 -> None for numeric
        # values, particle types are kept as numbers.
        output: Dict[str, Any] = {
            f"{key}_{self._extractor_name}": None for key in numeric_keys
        }
        for key in ["particle_type", "parent_type", "primary_type"]:
            output[f"{key}_{self._extractor_name}"] = 0
        output[f"primary_is_nu_{self._extractor_name}"] = False
        return output

    def _extract(self, frame: "icetray.I3Frame") -> Dict[str, Any]:
        """Extract the highest energy particle in the event."""
        output = {}
        if self.frame_contains_info(frame):
            HEParticle = dataclasses.I3Particle()
            HEParticle.energy = 0
            primary_energy = sum(
                prim.energy
                for prim in self.get_primaries(frame, self.daughters)
            )
            distance = -1.0
            EonEntrance = 0.0
            trackness = -1.0
            visible_length = -1.0
            # this part handles track particles
            if self._is_corsika:
                (
                    HEParticle,
                    EonEntrance,
                    distance,
                    visible_length,
                    containment,
                    visible_length_adjusted,
                ) = self.highest_energy_bundle(frame, self.min_e)
                trackness = 1.0

            else:

                (
                    HEParticleT,
                    EonEntranceT,
                    distanceT,
                    visible_lengthT,
                    containmentT,
                    visible_length_adjustedT,
                ) = self.highest_energy_track(frame, self.min_e)
                (
                    HEParticleC,
                    EonEntranceC,
                    distanceC,
                    containmentC,
                    visible_lengthC,
                    tracknessC,
                    visible_length_adjustedC,
                ) = self.highest_energy_starting(
                    frame, min_e=max(EonEntranceT, self.min_e)
                )

                if EonEntranceT >= EonEntranceC:
                    HEParticle = HEParticleT
                    EonEntrance = EonEntranceT
                    distance = distanceT
                    trackness = 1.0
                    containment = containmentT
                    visible_length = visible_lengthT
                    visible_length_adjusted = visible_length_adjustedT
                else:
                    HEParticle = HEParticleC
                    EonEntrance = EonEntranceC
                    distance = distanceC
                    trackness = tracknessC
                    containment = containmentC
                    visible_length = visible_lengthC
                    visible_length_adjusted = visible_length_adjustedC

            # NuE CC: use the interacting neutrino energy.
            # NC inside the hull: use the hadronic component energy.
            EonEntrance_adjusted = EonEntrance
            if not self._is_corsika:
                adjusted_energy = self.adjusted_energy_on_entrance(frame)
                if adjusted_energy > 0:
                    EonEntrance_adjusted = adjusted_energy

            try:
                parent_type = dataclasses.I3Particle.ParticleType(
                    dataclasses.I3MCTree.parent(
                        frame[self.mctree], HEParticle.id
                    ).type
                )
            except IndexError:
                parent_type = 0
            if primary_energy > 0:
                primary_fraction = EonEntrance / primary_energy
            else:
                primary_fraction = -1

            if visible_length != -1:
                primary = frame[self.mctree].get_primary(HEParticle.id)
                primary_is_nu, primary_type = primary.is_neutrino, primary.type
            else:
                primary_type = 0
                primary_is_nu = False
            output.update(
                {
                    "e_fraction_" + self._extractor_name: primary_fraction,
                    "distance_" + self._extractor_name: distance,
                    "e_on_entrance_" + self._extractor_name: EonEntrance,
                    "e_on_entrance_adjusted_"
                    + self._extractor_name: EonEntrance_adjusted,
                    "zenith_" + self._extractor_name: HEParticle.dir.zenith,
                    "azimuth_" + self._extractor_name: HEParticle.dir.azimuth,
                    "dir_x_" + self._extractor_name: HEParticle.dir.x,
                    "dir_y_" + self._extractor_name: HEParticle.dir.y,
                    "dir_z_" + self._extractor_name: HEParticle.dir.z,
                    "pos_x_" + self._extractor_name: HEParticle.pos.x,
                    "pos_y_" + self._extractor_name: HEParticle.pos.y,
                    "pos_z_" + self._extractor_name: HEParticle.pos.z,
                    "time_" + self._extractor_name: HEParticle.time,
                    "length_" + self._extractor_name: HEParticle.length,
                    "visible_length_" + self._extractor_name: visible_length,
                    "visible_length_adjusted_"
                    + self._extractor_name: visible_length_adjusted,
                    "trackness_" + self._extractor_name: trackness,
                    "interaction_shape_"
                    + self._extractor_name: HEParticle.shape,
                    "particle_type_" + self._extractor_name: HEParticle.type,
                    "containment_" + self._extractor_name: containment,
                    "parent_type_" + self._extractor_name: parent_type,
                    "primary_type_" + self._extractor_name: primary_type,
                    "primary_is_nu_" + self._extractor_name: primary_is_nu,
                }
            )

            # convert missing values padded with -1 to None
            for key, value in output.items():
                if "type" in key:
                    continue
                if value == -1:
                    output[key] = None
        return output

    def frame_contains_info(self, frame: "icetray.I3Frame") -> bool:
        """Check if the frame contains the MCTree."""
        return all(
            [self.mctree in frame.keys(), self.mmctracklist in frame.keys()]
        )

    def get_tracks(
        self, frame: "icetray.I3Frame"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get the tracks from the frame.

        Args:
        frame: I3Frame object
        """
        primaries = self.get_primaries(frame, self.daughters)
        # ids of the original primaries, before check_primary_energy may
        # replace a primary by its daughters; get_primary returns these
        primary_ids = {(p.id.majorID, p.id.minorID) for p in primaries}
        primaries = [self.check_primary_energy(frame, p) for p in primaries]

        MMCTrackList = frame[self.mmctracklist]
        if self.daughters and (
            not self._is_corsika
        ):  # expensive operation unecessary for CORSIKA
            # same daughter definition as highest_energy_starting
            descendant_ids = {
                (d.id.majorID, d.id.minorID)
                for d in self.get_descendants(frame, primaries)
            }
            MMCTrackList = simclasses.I3MMCTrackList(
                [
                    track
                    for track in MMCTrackList
                    if (
                        track.GetI3Particle().id.majorID,
                        track.GetI3Particle().id.minorID,
                    )
                    in descendant_ids
                ]
            )
        elif self._is_corsika and self.daughters:
            mctree = frame[self.mctree]
            MMCTrackList_filtered = []
            for track in MMCTrackList:
                try:
                    primary = mctree.get_primary(track.GetI3Particle())
                except RuntimeError as e:
                    if "particle not found" in str(e):
                        # get event header
                        self.warning(
                            f"Particle {track.GetI3Particle().id} not found in MCTree."
                            f" Skipping track in event {frame['I3EventHeader']}"
                        )
                        continue
                    raise e  # re-raise unexpected errors
                # compare by id; I3Particle equality compares all fields
                if (primary.id.majorID, primary.id.minorID) in primary_ids:
                    MMCTrackList_filtered.append(track)

            MMCTrackList = simclasses.I3MMCTrackList(MMCTrackList_filtered)

        MuonGun_tracks = np.array(
            MuonGun.Track.harvest(frame[self.mctree], MMCTrackList)
        )
        # harvest walks the MCTree, so it returns tracks in tree order and
        # drops MMC tracks whose particle is not in the tree; re-align the
        # MMC tracks to the harvested ones by particle id
        mmc_by_id = {
            (t.GetI3Particle().id.majorID, t.GetI3Particle().id.minorID): t
            for t in MMCTrackList
        }
        MMCTrackList = np.array(
            [
                mmc_by_id[(t.id.majorID, t.id.minorID)]
                for t in MuonGun_tracks
            ]
        )

        return (
            MuonGun_tracks,
            MMCTrackList,
        )

    def get_pos_dir_length(
        self, particles: "dataclasses.ListI3Particle"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the position, direction and length of the particles.

        Args:
        particles: List of I3Particles
        """
        pos, direc, lengths = np.asarray(
            [
                [np.array(p.pos), np.array(p.dir * 1), p.length]
                for p in particles
            ],
            dtype=object,
        ).T
        lengths = lengths.astype(float)

        # replace length nan with 0
        lengths[np.isnan(lengths)] = 0
        return pos, direc, lengths

    def get_bundle_HEP(
        self, particles: np.array
    ) -> Tuple["dataclasses.I3Particle", np.ndarray, bool]:
        """Get the energy averaged particle of a list of particles.

        Args:
        particles: List of I3Particles
        """
        if len(particles) == 0:
            return dataclasses.I3Particle(), np.array([]), True

        energies, lengths = np.array(
            [[p.energy, p.length] for p in particles]
        ).T
        loc_max = np.argmax(energies)
        # Inherit from the highest energy particle
        bundle = particles[loc_max]

        intersections = self.hull.surface.intersection(bundle.pos, bundle.dir)

        if np.isnan(intersections.first):
            # check if the particle does not intersect the hull,
            # if so return an empty particle
            # This check might be redundant.
            return dataclasses.I3Particle(), np.array([]), True

        length_mask = lengths > intersections.first

        return bundle, length_mask, False

    def capped_visible_length(
        self, intersections: Any, track_length: float
    ) -> float:
        """Get the length of a track inside the hull, up to the track's end.

        Args:
        intersections: Hull intersections along the track, with `first` and
            `second` measured from the track's start.
        track_length: Length of the track. If nan, the track is assumed to
            leave the hull.
        """
        end = np.fmin(intersections.second, track_length)
        return max(float(end - max(intersections.first, 0)), 0.0)

    def highest_energy_track(
        self, frame: "icetray.I3Frame", min_e: float = 0
    ) -> Tuple["dataclasses.I3Particle", float, float, float, int, float]:
        """Get the highest energy track in the event.

        Returns the particle, energy on entrance, distance, visible length,
        containment and adjusted visible length (capped at the track's end).

        Args:
        frame: I3Frame object
        checked_id: dict of already checked particle ids
        min_e: minimum energy for a particle to be considered
        """
        particle = dataclasses.I3Particle()
        EonEntrance = 0.0
        distance = -1.0
        visible_length = -1.0
        visible_length_adjusted = -1.0
        containment = -1

        MuonGun_tracks, MMCTrackList = self.get_tracks(frame)

        energies = np.array([track.energy for track in MuonGun_tracks])

        min_e_mask = energies > min_e
        energies = energies[min_e_mask]
        if len(energies) == 0:
            return (
                particle,
                EonEntrance,
                distance,
                visible_length,
                containment,
                visible_length_adjusted,
            )
        MuonGun_tracks = MuonGun_tracks[min_e_mask]
        MMCTrackList = MMCTrackList[min_e_mask]
        track_particles = np.array(
            [track.GetI3Particle() for track in MMCTrackList]
        )

        pos, direc, lengths = self.get_pos_dir_length(track_particles)

        pos = np.stack(pos)
        direc = np.stack(direc)

        sphere_mask, t_pos, t_neg = (
            self.hull.rays_and_sphere_intersection_check(pos, direc, lengths)
        )
        # apply sphere mask
        energies = energies[sphere_mask]
        MuonGun_tracks = MuonGun_tracks[sphere_mask]
        MMCTrackList = MMCTrackList[sphere_mask]
        track_particles = track_particles[sphere_mask]
        lengths = lengths[sphere_mask]
        t_pos = t_pos[sphere_mask]
        t_neg = t_neg[sphere_mask]

        assert len(MuonGun_tracks) == len(
            MMCTrackList
        ), "MuonGun and MCTracklist have different lengths"

        while len(energies) > 0:
            loc = np.argmax(energies)
            track = MMCTrackList[loc]
            track_particle = track_particles[loc]
            length = lengths[loc]
            MGtrack = MuonGun_tracks[loc]
            energies = np.delete(energies, loc)
            MMCTrackList = np.delete(MMCTrackList, loc)
            MuonGun_tracks = np.delete(MuonGun_tracks, loc)
            track_particles = np.delete(track_particles, loc)
            lengths = np.delete(lengths, loc)

            if track_particle.energy > EonEntrance:
                intersections = self.hull.surface.intersection(
                    track_particle.pos, track_particle.dir
                )
                if (not np.isnan(intersections.first)) & (
                    intersections.first < length
                ):
                    try:
                        tmp_EonEntrance = MGtrack.get_energy(
                            max(intersections.first, 0)
                        )
                    # Catch MuonGun errors
                    except RuntimeError as e:
                        if (
                            "sum of losses is smaller than "
                            "energy at last checkpoint" in str(e)
                        ):
                            hdr = frame["I3EventHeader"]
                            e.add_note(
                                f"Error in MuonGun track in event {hdr}"
                            )
                            self.warning(
                                f"Detected corrupt track in {hdr}: {e}"
                            )
                            continue
                        else:
                            raise  # re-raise unexpected errors

                    if tmp_EonEntrance > EonEntrance:
                        tmp_visible_length = intersections.second - max(
                            intersections.first, 0
                        )

                        # It can happen that both intersections are negative
                        # in this case the particle never reaches the detector
                        # and therefore should not be considered for the HEP
                        if tmp_visible_length < 0:
                            continue

                        particle = track_particle
                        EonEntrance = tmp_EonEntrance
                        visible_length = tmp_visible_length
                        visible_length_adjusted = self.capped_visible_length(
                            intersections, track_particle.length
                        )

                        e_mask = energies > EonEntrance
                        energies = energies[e_mask]
                        MMCTrackList = MMCTrackList[e_mask]
                        MuonGun_tracks = MuonGun_tracks[e_mask]
                        track_particles = track_particles[e_mask]
                        lengths = lengths[e_mask]
                        containment = track_containment(
                            intersections.first, intersections.second, length
                        )
                        # The energy, visible length and containment above
                        # use the padded hull. Whether pos is the start of
                        # the track or its closest approach to the detector
                        # centre uses the hull of _starting_hull.
                        pos_intersections = self._starting_hull(
                            frame
                        ).surface.intersection(
                            track_particle.pos, track_particle.dir
                        )
                        pos_containment = track_containment(
                            pos_intersections.first,
                            pos_intersections.second,
                            length,
                        )
                        if pos_containment in [
                            GN_containment_types.contained.value,
                            GN_containment_types.starting.value,
                        ]:
                            # If the track is contained or starting
                            # pos is the starting position.
                            starting_pos = np.array(
                                [track.GetXi(), track.GetYi(), track.GetZi()]
                            )
                            distance = np.sqrt((starting_pos**2).sum())
                            particle.pos = dataclasses.I3Position(
                                starting_pos[0],
                                starting_pos[1],
                                starting_pos[2],
                            )
                            particle.time = track.GetTi()
                        else:
                            closest_pos = np.array(
                                [
                                    track.GetXc(),
                                    track.GetYc(),
                                    track.GetZc(),
                                ]
                            )
                            # If the track is stopping or throughgoing,
                            # pos is point closest to detector center.
                            distance = np.sqrt((closest_pos**2).sum())
                            particle.pos = dataclasses.I3Position(
                                closest_pos[0], closest_pos[1], closest_pos[2]
                            )
                            particle.time = track.GetTc()

        return (
            particle,
            EonEntrance,
            distance,
            visible_length,
            containment,
            visible_length_adjusted,
        )

    def _starting_hull(self, frame: "icetray.I3Frame") -> GCD_hull:
        """Return the hull used to decide whether an event is starting.

        NuMu CC events (|PDG| 14 and InteractionType 1) use
        `numu_starting_hull` if given, all other events use the hull given to
        the extractor.

        Args:
            frame: I3Frame object
        """
        weight_dict = (
            frame["I3MCWeightDict"] if "I3MCWeightDict" in frame else None
        )
        if (
            self.numu_starting_hull is not None
            and weight_dict is not None
            and "InteractionType" in weight_dict
            and int(weight_dict["InteractionType"]) == 1
            and "PolyplopiaPrimary" in frame
            and abs(frame["PolyplopiaPrimary"].pdg_encoding) == 14
        ):
            return self.numu_starting_hull
        return self.hull

    def highest_energy_starting(  # noqa: C901
        self,
        frame: "icetray.I3Frame",
        min_e: float = 0,
    ) -> Tuple[
        "dataclasses.I3Particle", float, float, int, float, float, float
    ]:
        """Get the highest energy starting particle in the event.

        Returns the particle, energy on entrance, distance, containment,
        visible length, trackness and adjusted visible length. The adjusted
        visible length is the maximum over the visible tracks and cascades,
        with track lengths capped at the end of the track. The original
        visible length is kept for consistency; it holds the uncapped value
        of the last track unless cascades are present.

        Args:
        frame: I3Frame object
        min_e: minimum energy for a particle to be considered
        """
        hull = self._starting_hull(frame)
        EonEntrance = 0.0
        dummy_particle = dataclasses.I3Particle()
        dummy_particle.energy = 0.0
        distance = -1.0
        containment = GN_containment_types.no_intersect.value
        visible_length = 0.0
        visible_length_adjusted = 0.0
        if self.daughters:
            primaries = self.get_primaries(frame, self.daughters)
            primaries = [
                self.check_primary_energy(frame, p) for p in primaries
            ]

            particles = self.get_descendants(frame, primaries)

            e_p = []
            for part in particles:
                if (part.energy > min_e) & (~part.is_track):
                    e_p.append(np.array([part.energy, part]))

            e_p = np.array(e_p).T

        else:

            particles = frame[self.mctree]

            e_p = np.array(
                [
                    np.array([p.energy, p])
                    for p in particles
                    if (p.energy > min_e) & (not p.is_track)
                ]
            ).T

        if len(e_p) == 0:
            return (
                dummy_particle,
                EonEntrance,
                distance,
                containment,
                visible_length,
                -1,
                visible_length_adjusted,
            )

        energies = e_p[0]
        particles = e_p[1]

        pos, direc, lengths = self.get_pos_dir_length(particles)
        pos = pos + direc * lengths
        pos = np.stack(pos)
        in_volume = hull.point_in_hull(pos)
        particles = particles[in_volume]
        energies = energies[in_volume]
        pos = pos[in_volume]

        if len(particles) == 0:
            return (
                dummy_particle,
                EonEntrance,
                distance,
                containment,
                visible_length,
                -1,
                visible_length_adjusted,
            )

        # Move the particle position to the interaction vertex.
        HE_loc = np.argmax(energies)
        entry_particle = particles[HE_loc]
        entry_particle.pos = dataclasses.I3Position(
            pos[HE_loc][0], pos[HE_loc][1], pos[HE_loc][2]
        )
        # For starting tracks the time we are interested in is the time
        # at the interaction point i.e. the end of the generating particle.
        entry_particle.time = entry_particle.time + (
            entry_particle.length / entry_particle.speed
        )
        # distance to the interaction vertex
        distance = np.sqrt((pos[HE_loc] ** 2).sum())
        # Get all the visible particles produced by the entry particle
        visible_particles = self.get_visible_produced_particles(
            frame, entry_particle
        )
        # split the visible particles into tracks and cascades
        tracks = np.array([p for p in visible_particles if p.is_track])
        cascades = np.array([p for p in visible_particles if p.is_cascade])
        # if the tracks start inside the detector we consider the energy to
        # be reconstructable and therefore added to the energy on entrance
        E_tracks = 0
        if len(tracks) > 0:
            tracks_in_volume = hull.point_in_hull(
                np.array([p.pos for p in tracks])
            )
            tracks = tracks[tracks_in_volume]
            E_tracks = np.sum([p.energy for p in tracks])
            EonEntrance += E_tracks
            # get the visible length of the track
            t_containments = []
            real_track = False
            for track in tracks:
                intersections = hull.surface.intersection(
                    track.pos, track.dir
                )

                visible_length = intersections.second - max(
                    intersections.first, 0
                )

                # It can happen that both intersections are negative
                # in this case the particle never reaches the detector
                # and therefore should not be considered for the HEP
                if visible_length < 0:
                    continue
                visible_length_adjusted = max(
                    visible_length_adjusted,
                    self.capped_visible_length(intersections, track.length),
                )

                # Check if we have a single topologically "real" track
                if not real_track:
                    if not dataclasses.I3MCTree.parent(
                        frame[self.mctree], track.id
                    ).is_cascade:
                        real_track = True
                # decide the containment of the track
                temp_containment = track_containment(
                    intersections.first, intersections.second, track.length
                )
                assert temp_containment in [
                    GN_containment_types.contained.value,
                    GN_containment_types.starting.value,
                ], "Invalid containment type"
                t_containments.append(temp_containment)
        # for the cascades we need to check that they are still in the detector
        # at the generation point we consider the energy to be reconstructable
        # if the cascade starts inside the detector
        E_cascades = 0
        if len(cascades) > 0:
            cascades_in_volume = hull.point_in_hull(
                np.array([p.pos for p in cascades])
            )
            cascades = cascades[cascades_in_volume]
            E_cascades = np.sum([p.energy for p in cascades])
            EonEntrance += E_cascades
            # get the visible length of the cascade
            c_containments = []
            for cascade in cascades:
                cascade_terminal_pos = np.array(
                    cascade.pos + cascade.dir * cascade.length
                )
                cascade_extent = np.sqrt(
                    np.sum((entry_particle.pos - cascade_terminal_pos) ** 2)
                )
                visible_length = max(visible_length, cascade_extent)
                visible_length_adjusted = max(
                    visible_length_adjusted, cascade_extent
                )
                terminal_in_hull = hull.point_in_hull(
                    cascade_terminal_pos
                )
                if terminal_in_hull:
                    c_containments.append(GN_containment_types.contained.value)
                else:
                    c_containments.append(
                        GN_containment_types.partly_contained.value
                    )

        if EonEntrance == 0:
            containment = GN_containment_types.no_intersect.value
            return (
                entry_particle,
                EonEntrance,
                distance,
                containment,
                visible_length,
                -1,
                visible_length_adjusted,
            )

        if len(tracks) > 0:
            if len(cascades) > 0:
                if (
                    all(
                        [
                            t == GN_containment_types.stopping.value
                            for t in t_containments
                        ]
                    )
                    & all(cascades_in_volume)
                    & all(
                        [
                            c == GN_containment_types.contained.value
                            for c in c_containments
                        ]
                    )
                ):
                    containment = GN_containment_types.contained.value
                else:
                    if real_track:
                        containment = GN_containment_types.starting.value
                    else:
                        containment = (
                            GN_containment_types.partly_contained.value
                        )
            else:
                if all(
                    [
                        t == GN_containment_types.stopping.value
                        for t in t_containments
                    ]
                ):
                    containment = GN_containment_types.contained.value
                else:
                    containment = GN_containment_types.starting.value
        else:
            if len(cascades) > 0:
                if all(cascades_in_volume) & all(
                    [
                        c == GN_containment_types.contained.value
                        for c in c_containments
                    ]
                ):
                    containment = GN_containment_types.contained.value
                else:
                    containment = GN_containment_types.partly_contained.value
        return (
            entry_particle,
            EonEntrance,
            distance,
            containment,
            visible_length,
            E_tracks / (E_tracks + E_cascades),
            visible_length_adjusted,
        )

    def highest_energy_bundle(
        self, frame: "icetray.I3Frame", min_e: float = 0
    ) -> Tuple["dataclasses.I3Particle", float, float, float, int, float]:
        """Get the highest energy bundle in the event.

        Returns the bundle, energy on entrance, distance, visible length,
        containment and adjusted visible length (visible length of the
        highest energy muon, capped at the muon's end).

        Args:
        frame: I3Frame object
        min_e: minimum energy for a particle to be considered
        """
        particle = dataclasses.I3Particle()
        EonEntrance = 0.0
        distance = -1.0
        containment = None
        visible_length = -1
        visible_length_adjusted = -1
        closest_time = None

        MuonGun_tracks, MMCTrackList = self.get_tracks(frame)
        energies = np.array([track.energy for track in MuonGun_tracks])

        min_e_mask = energies > min_e
        energies = energies[min_e_mask]
        if len(energies) == 0:
            return (
                particle,
                EonEntrance,
                distance,
                visible_length,
                GN_containment_types.no_intersect.value,
                visible_length_adjusted,
            )

        MuonGun_tracks = MuonGun_tracks[min_e_mask]
        MMCTrackList = MMCTrackList[min_e_mask]
        track_particles = np.array(
            [track.GetI3Particle() for track in MMCTrackList]
        )

        pos, direc, lengths = self.get_pos_dir_length(track_particles)

        pos = np.stack(pos)
        direc = np.stack(direc)

        sphere_mask, t_pos, t_neg = (
            self.hull.rays_and_sphere_intersection_check(pos, direc, lengths)
        )

        energies = energies[sphere_mask]
        MuonGun_tracks = MuonGun_tracks[sphere_mask]
        MMCTrackList = MMCTrackList[sphere_mask]
        track_particles = track_particles[sphere_mask]
        lengths = lengths[sphere_mask]

        assert len(MuonGun_tracks) == len(
            MMCTrackList
        ), "MuonGun and MCTracklist have different lengths"

        no_intersect = True
        bundle, length_mask, no_intersect = self.get_bundle_HEP(
            track_particles
        )

        if no_intersect:
            # If the particle does not intersect the hull,
            # return an empty particle
            return (
                particle,
                EonEntrance,
                distance,
                visible_length,
                GN_containment_types.no_intersect.value,
                visible_length_adjusted,
            )

        energies = energies[length_mask]
        MuonGun_tracks = MuonGun_tracks[length_mask]
        MMCTrackList = MMCTrackList[length_mask]
        track_particles = track_particles[length_mask]
        lengths = lengths[length_mask]

        containment = GN_containment_types.stopping_bundle.value
        highest_e = 0
        for track, MGtrack in zip(MMCTrackList, MuonGun_tracks):
            intersections = self.hull.surface.intersection(
                MGtrack.pos, MGtrack.dir
            )

            # Particles that passed the sphere check but
            # do not actually intersect the hull
            if intersections.second < 0:
                continue

            try:
                track_energy = MGtrack.get_energy(intersections.first)
            # Catch MuonGun errors
            except RuntimeError as e:
                if (
                    "sum of losses is smaller than "
                    "energy at last checkpoint" in str(e)
                ):
                    hdr = frame["I3EventHeader"]
                    e.add_note(f"Error in MuonGun track in event {hdr}")
                    self.warning(f"Detected corrupt track in {hdr}: {e}")
                    return (
                        dataclasses.I3Particle(),
                        0.0,
                        -1.0,
                        -1,
                        GN_containment_types.no_intersect.value,
                        -1,
                    )
                else:
                    raise  # re-raise unexpected errors

            EonEntrance += track_energy
            if track_energy > highest_e:
                highest_e = track_energy
                closest_pos = np.array(
                    [
                        track.GetXc(),
                        track.GetYc(),
                        track.GetZc(),
                    ]
                )

                closest_time = track.GetTc()

                if intersections.second > 0:
                    visible_length = intersections.second - intersections.first
                    visible_length_adjusted = self.capped_visible_length(
                        intersections, MGtrack.length
                    )
                    if MGtrack.length > intersections.second:
                        containment = (
                            GN_containment_types.throughgoing_bundle.value
                        )

        # If no intersection.second is every positive
        # the visible_length can still be negative here
        # this means that all particles that passed the
        # sphere check do not actually make it to the real hull
        if visible_length < 0:
            return (
                dataclasses.I3Particle(),
                0.0,
                -1.0,
                -1,
                GN_containment_types.no_intersect.value,
                -1,
            )

        assert (
            visible_length >= 0
        ), f"Visible length is negative for particle {frame['I3EventHeader']}"

        bundle.pos = dataclasses.I3Position(
            closest_pos[0], closest_pos[1], closest_pos[2]
        )
        bundle.time = closest_time
        distance = np.sqrt((np.array(closest_pos) ** 2).sum())

        return (
            bundle,
            EonEntrance,
            distance,
            visible_length,
            containment,
            visible_length_adjusted,
        )

    def adjusted_energy_on_entrance(self, frame: "icetray.I3Frame") -> float:
        """Get the adjusted energy on entrance for NuE CC and NC events.

        - NuE CC: energy of the interacting NuE/NuEBar.
        - NC with the interaction vertex inside the hull: summed energy of
          the non-neutrino daughters at the vertex (hadronic component).
          This is the true MCTree energy, not scaled to EM-equivalent
          light yield, consistent with `e_on_entrance`.

        Interaction vertices are found by walking down the neutrino chain from
        the MCTree primaries. A vertex is a neutrino with non-neutrino
        daughters; it is CC if none of its daughters is a neutrino and NC if
        one is and no charged lepton is present. The interaction type is
        taken from I3MCWeightDict["InteractionType"] (1: CC, 2: NC,
        3: Glashow resonance) if available. Without it, NuE CC additionally
        requires an e-/e+ daughter, which excludes hadronic Glashow events.

        Args:
        frame: I3Frame object

        Returns:
            Adjusted energy, -1 if the event is neither NuE CC nor NC inside
            the hull.
        """
        nue_types = [
            dataclasses.I3Particle.NuE,
            dataclasses.I3Particle.NuEBar,
        ]
        e_types = [
            dataclasses.I3Particle.EMinus,
            dataclasses.I3Particle.EPlus,
        ]
        charged_lepton_types = e_types + [
            dataclasses.I3Particle.MuMinus,
            dataclasses.I3Particle.MuPlus,
            dataclasses.I3Particle.TauMinus,
            dataclasses.I3Particle.TauPlus,
        ]
        weight_dict = (
            frame["I3MCWeightDict"] if "I3MCWeightDict" in frame else None
        )
        interaction_type = -1
        if (weight_dict is not None) and ("InteractionType" in weight_dict):
            interaction_type = int(weight_dict["InteractionType"])
            if interaction_type not in [1, 2]:
                return -1.0

        mctree = frame[self.mctree]
        nue_cc_energy = -1.0
        nc_hadronic_energy = -1.0
        neutrinos = [p for p in mctree.get_primaries() if p.is_neutrino]
        while len(neutrinos) > 0:
            neutrino = neutrinos.pop()
            daughters = mctree.get_daughters(neutrino)
            daughter_neutrinos = [d for d in daughters if d.is_neutrino]
            others = [d for d in daughters if not d.is_neutrino]
            neutrinos.extend(daughter_neutrinos)
            # No interaction (e.g. propagation step) or no daughters
            if len(others) == 0:
                continue
            if len(daughter_neutrinos) == 0:  # CC
                if (neutrino.type in nue_types) & (
                    (interaction_type == 1)
                    | any(d.type in e_types for d in others)
                ):
                    nue_cc_energy = max(nue_cc_energy, neutrino.energy)
            elif not any(d.type in charged_lepton_types for d in others):  # NC
                vertex = np.array(others[0].pos)
                if self.hull.point_in_hull(vertex):
                    nc_hadronic_energy = max(
                        nc_hadronic_energy, sum(d.energy for d in others)
                    )

        if interaction_type == 1:
            return nue_cc_energy
        if interaction_type == 2:
            return nc_hadronic_energy
        return nue_cc_energy if nue_cc_energy > 0 else nc_hadronic_energy

    def get_visible_produced_particles(
        self, frame: "icetray.I3Frame", particle: "dataclasses.I3Particle"
    ) -> "dataclasses.ListI3Particle":
        """Get the visible particles produced by a particle.

        Produces a list of particles that are produced by the input particle
        down to the final node particles

        Args:
        frame: I3Frame object
        particle: I3Particle object
        """
        daughters = dataclasses.I3MCTree.get_daughters(
            frame[self.mctree], particle
        )
        visible_particles = dataclasses.ListI3Particle()
        while len(daughters) > 0:
            daughter = daughters[0]
            daughters = daughters[1:]
            if daughter.is_neutrino:
                daughters.extend(
                    dataclasses.I3MCTree.get_daughters(
                        frame[self.mctree], daughter
                    )
                )
            if daughter.is_cascade & (
                daughter.shape == dataclasses.I3Particle.ParticleShape.Dark
            ):
                daughters.extend(
                    dataclasses.I3MCTree.get_daughters(
                        frame[self.mctree], daughter
                    )
                )
            else:
                visible_particles.append(daughter)
        return visible_particles

    def get_descendants(
        self,
        frame: "icetray.I3Frame",
        particle: Union[
            "dataclasses.I3Particle", List["dataclasses.I3Particle"]
        ],
    ) -> "dataclasses.ListI3Particle":
        """Get the descendants of a particle and the particle as a list.

        Args:
            frame: I3Frame object
            particle: I3Particle object
        """
        if isinstance(particle, (list, dataclasses.ListI3Particle)):
            ret = []
            for p in particle:
                ret.extend(self.get_descendants(frame, p))
            return ret
        else:
            daughters = frame[self.mctree].get_daughters(particle)
            if len(daughters) == 0:
                return [particle]
            else:
                ret = []
                ret.append(particle)
                for p in daughters:
                    ret.extend(self.get_descendants(frame, p))
                return ret