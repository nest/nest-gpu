/*
 *  special_members_test.cpp
 *
 *  This file is part of NEST GPU.
 *
 *  Copyright (C) 2021 The NEST Initiative
 *
 *  NEST GPU is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 2 of the License, or
 *  (at your option) any later version.
 *
 *  NEST GPU is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with NEST GPU.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

// Special members of the SAPI types, checked at compile time: every type is
// movable, only trivially copyable types are copyable, and the documented
// exceptions keep exactly their exception. Each type is listed in one
// category; a type that changes category (a copy that comes back, a lost
// move, a type that stops being trivially copyable) fails the build of this
// test. Templates are checked for Coord2D and Coord3D. Types defined only in
// .cpp files or as protected nested types are not reachable here.

#include <cstdint>
#include <random>
#include <type_traits>

#include "cg_creators.h"
#include "connection_rules.h"
#include "coordinate_geometry.h"
#include "gf2d_geometry.h"
#include "gf_creators.h"
#include "grid_generation.h"
#include "mask2d_geometry.h"
#include "mask_collection.h"
#include "mask_creators.h"
#include "nf_creators.h"
#include "node_containers_init.h"
#include "node_creation.h"
#include "node_insertion.h"
#include "node_slicing.h"
#include "payload_preparation.h"
#include "sapi_forward_declarations.h"
#include "spatial_communication.h"
#include "spatial_containers.h"
#include "spatial_manager.h"

#include "api_converters.h"
#include "c_api.h"
#include "garbage_collector.h"
#include "tile3d_geometry.h"

using namespace sapi;

namespace {
template <typename T>
constexpr bool copyable_and_movable =
    std::is_copy_constructible_v<T> && std::is_copy_assignable_v<T> &&
    std::is_move_constructible_v<T> && std::is_move_assignable_v<T>;

// Plain data: copyable because trivially copyable
template <typename T>
constexpr bool trivially_copyable =
    std::is_trivially_copyable_v<T> && copyable_and_movable<T>;

// Copyable although not trivially copyable: a documented exception
template <typename T>
constexpr bool copyable_by_exception =
    !std::is_trivially_copyable_v<T> && copyable_and_movable<T>;

// Constructible by copy and move, never assignable
template <typename T>
constexpr bool cloneable_only =
    std::is_copy_constructible_v<T> && std::is_move_constructible_v<T> &&
    !std::is_copy_assignable_v<T> && !std::is_move_assignable_v<T>;

template <typename T>
constexpr bool not_copyable =
    !std::is_copy_constructible_v<T> && !std::is_copy_assignable_v<T>;

// The default for every type that owns data; the moves must not throw, so
// that std::vector reallocation moves the elements instead of copying them
template <typename T>
constexpr bool move_only =
    not_copyable<T> && std::is_nothrow_move_constructible_v<T> &&
    std::is_nothrow_move_assignable_v<T>;

// Const members, locks or held addresses forbid the assignment
template <typename T>
constexpr bool move_constructible_only =
    not_copyable<T> && std::is_move_constructible_v<T> &&
    !std::is_move_assignable_v<T>;

// Polymorphic bases and identities: neither copied nor moved
template <typename T>
constexpr bool immovable =
    not_copyable<T> && !std::is_move_constructible_v<T> &&
    !std::is_move_assignable_v<T>;
} // namespace

#define BOTH_DIMENSIONS(CATEGORY, TYPE)                                        \
  static_assert(CATEGORY<TYPE<Coord2D>>, #TYPE "<Coord2D>: " #CATEGORY);       \
  static_assert(CATEGORY<TYPE<Coord3D>>, #TYPE "<Coord3D>: " #CATEGORY)

// Trivially copyable plain data
static_assert(trivially_copyable<Coord2D>);
static_assert(trivially_copyable<Coord3D>);
BOTH_DIMENSIONS(trivially_copyable, Simplex);
BOTH_DIMENSIONS(trivially_copyable, Displacement);
BOTH_DIMENSIONS(trivially_copyable, CircumscribedRadius);
BOTH_DIMENSIONS(trivially_copyable, WrapGeometry);
BOTH_DIMENSIONS(trivially_copyable, PossibleConnections);
BOTH_DIMENSIONS(trivially_copyable, DimensionalNavigator);
BOTH_DIMENSIONS(trivially_copyable, LeafCreationJob);
static_assert(trivially_copyable<FaceWrap>);
static_assert(trivially_copyable<UnaryFunctor>);
static_assert(trivially_copyable<DisplacementFunctor>);
static_assert(trivially_copyable<ConnectionInfo>);
static_assert(trivially_copyable<ConnectionBounds>);
static_assert(trivially_copyable<PayloadSizes>);
static_assert(trivially_copyable<StopWatch>);
// C ABI structs mirrored by ctypes
static_assert(trivially_copyable<PairT<int, int>>);
static_assert(trivially_copyable<TripletT<int, int, int>>);
static_assert(trivially_copyable<ArrayT<int>>);
static_assert(trivially_copyable<NodesViewStruct>);
static_assert(trivially_copyable<PositionViewStruct>);
static_assert(trivially_copyable<ConnectionViewStruct>);
static_assert(trivially_copyable<ConnectionCountsViewStruct>);
static_assert(trivially_copyable<GridViewStruct>);
static_assert(trivially_copyable<GPStruct>);
static_assert(trivially_copyable<MPStruct>);
static_assert(trivially_copyable<CPStruct>);

// Exceptions: per-thread prototypes that TAArray::clone copies, and their
// members
static_assert(copyable_by_exception<ConnectionGenerator>);
static_assert(copyable_by_exception<NFCollection>);
static_assert(copyable_by_exception<NumericFunctor>);
BOTH_DIMENSIONS(copyable_by_exception, GFCollection);
BOTH_DIMENSIONS(copyable_by_exception, GridTargetPositionShifts);
BOTH_DIMENSIONS(copyable_by_exception, ShiftedOriginCreator);
BOTH_DIMENSIONS(copyable_by_exception, CachedTileCreator);
BOTH_DIMENSIONS(copyable_by_exception, MaskCollection);
static_assert(copyable_by_exception<TimerRegister>);
// Exceptions: InplaceVector copies only its used slots, and its holders
static_assert(copyable_by_exception<InplaceVector<space_t, 4>>);
static_assert(copyable_by_exception<InplaceVector<Coord3D, 8>>);
BOTH_DIMENSIONS(copyable_by_exception, Mask);
// Exception: plain data holding a std::pair (NodeSequence)
BOTH_DIMENSIONS(copyable_by_exception, LeafSliceJob);
// Exception: the engine is cloned per thread and its const members forbid
// assignment
static_assert(cloneable_only<AnyRNG_T<uint32_t>>);

// Move-only owners
BOTH_DIMENSIONS(move_only, Tile);
BOTH_DIMENSIONS(move_only, TileGrid);
BOTH_DIMENSIONS(move_only, BoundingBox);
BOTH_DIMENSIONS(move_only, TilePairInfo);
BOTH_DIMENSIONS(move_only, TileSetInfo);
BOTH_DIMENSIONS(move_only, CommunicationInfo);
BOTH_DIMENSIONS(move_only, RankPairInfo);
BOTH_DIMENSIONS(move_only, DistributedPairInfo);
static_assert(move_only<CreatorRegistry<Mask<Coord2D>>>);
static_assert(move_only<CAPI>);
static_assert(move_only<GC>);
static_assert(move_only<ConnectionVectors>);
static_assert(move_only<RankConnectionInfo>);
static_assert(move_only<DistributedConnectionInfo>);
static_assert(move_only<IndexedNodeCoordinates>);
static_assert(move_only<GridVertexMap>);
static_assert(move_only<ConnectionCounts>);
static_assert(move_only<GridParameters>);
static_assert(move_only<MaskParameters>);
static_assert(move_only<ConnectionParameters>);
static_assert(move_only<PrismDimensions>);
static_assert(move_only<ScopedTimer>);
static_assert(move_only<RecordedTimes>);
static_assert(move_only<TimerManager>);
static_assert(move_only<TAArray<TimerRegister>>);
#ifdef HAVE_MPI
static_assert(move_only<QueuedRequests>);
#endif
// Derived creators move; their base forbids copies (no slicing)
static_assert(move_only<SOCCreator<Coord2D, TILE_SHAPE::RECTANGLE>>);
static_assert(move_only<CTCCreator<Coord2D, TILE_SHAPE::RECTANGLE>>);

// Move-constructible only: const members (ConnectionTask, GridNeighborhood,
// RandomManager and the state holding it) or locks (OmpLock, TilePosition)
BOTH_DIMENSIONS(move_constructible_only, ConnectionTask);
BOTH_DIMENSIONS(move_constructible_only, TilePosition);
static_assert(move_constructible_only<GridNeighborhood>);
static_assert(move_constructible_only<RandomManager>);
static_assert(move_constructible_only<SpatialManagerState>);
static_assert(move_constructible_only<OmpLock>);

// Immovable: polymorphic bases and identities
static_assert(immovable<StateLessCreator<Mask<Coord2D>>>);
static_assert(immovable<RNGConcept<uint32_t>>);
static_assert(immovable<RNGModel<std::mt19937>>);
static_assert(immovable<OmpLockGuard>);
static_assert(immovable<SpatialManager>);

int main() { return 0; }
