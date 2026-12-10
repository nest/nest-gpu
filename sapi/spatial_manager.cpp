/*
 *  spatial_manager.cpp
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

#include <cassert>
#include <forward_list>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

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

namespace sapi {
struct BaseDimensionState {
  virtual ~BaseDimensionState() noexcept = default;
};

namespace {
template <Coordinate CoordT> struct DimensionState final : BaseDimensionState {
  DimensionState() {
    initialize_mk_registry(mk_registry_);
    initialize_uf_registry(uf_registry_);
    initialize_df_registry(df_registry_);
    initialize_cg_registry(cg_registry_);
    initialize_gsc_registry(gsc_registry_);
    initialize_soc_registry(soc_registry_);
    initialize_ctc_registry(ctc_registry_);
  }

  // Resized to the current number of threads
  void prepare_thread_arrays() {
    gc_array_.prepare();
    mc_array_.prepare();
    cg_array_.prepare();
  }

  TileGrid<CoordT> tile_grid_;
  GridNodeCollection<CoordT> grid_collection_;
  bool initialized_ = false;
  CreatorRegistry<UnaryFunctor> uf_registry_;
  CreatorRegistry<Mask<CoordT>> mk_registry_;
  CreatorRegistry<DisplacementFunctor> df_registry_;
  CreatorRegistry<ConnectionGenerator> cg_registry_;
  CreatorRegistry<CachedTileCreator<CoordT>> ctc_registry_;
  CreatorRegistry<GridTargetPositionShifts<CoordT>> gsc_registry_;
  CreatorRegistry<ShiftedOriginCreator<CoordT>> soc_registry_;
  TAArray<GFCollection<CoordT>> gc_array_;
  // Periods and staggers of the grid, for the edge-wrap check of blueprints
  WrapGeometry<CoordT> wrap_geometry_;
  TAArray<MaskCollection<CoordT>> mc_array_;
  TAArray<ConnectionGenerator> cg_array_;
  // Temporaries for distribution/insertion of nodes in tiles
  // after getting rank node sequences
  std::forward_list<RankTileIdxNodeCountPairs> temp_node_generation_data_;
  std::forward_list<std::pair<RankTileIdxNodeCountPairs, TiledCoordMap<CoordT>>>
      temp_node_insertion_data_;
};

// The manager's operations per coordinate type: the manager's common state,
// the state of its dimensions, then the arguments of the manager method
namespace impl {
template <Coordinate CoordT>
bool is_initialized(const SpatialManagerState &manager,
                    const DimensionState<CoordT> &state) {
  // A rank without tiles has an empty grid collection, so emptiness cannot
  // tell whether the grid was initialized
  assert(!state.initialized_ ||
         (state.tile_grid_.has_split_ &&
          manager.grid_neighborhood_.has_owners_ &&
          state.grid_collection_.empty() ==
              manager.grid_neighborhood_.locally_owned_tiles_->empty()));
  return state.initialized_;
}

template <Coordinate CoordT>
void throw_if_not_initialized(const SpatialManagerState &manager,
                              const DimensionState<CoordT> &state) {
  if (!is_initialized(manager, state))
    throw std::runtime_error("Spatial grid not initialized");
}

template <Coordinate CoordT>
split_t initialize_grid_parameters(
    SpatialManagerState &manager, DimensionState<CoordT> &state,
    const std::vector<std::set<tileidx_t>> &rank_tiles_ownership,
    const GridParameters &grid_parameters) {
  ScopedTimer gpt(manager.rank_timer_registry_, "grid_param_time");

  const auto gc = construct_gf_collection<CoordT>(
      grid_parameters.grid_origin_, grid_parameters.grid_dimensions_,
      grid_parameters.tile_type_, grid_parameters.tile_side_lengths_,
      grid_parameters.tile_angular_offsets_, state.gsc_registry_,
      state.soc_registry_, state.ctc_registry_);

  // Number of tiles, in a wider type than tileidx_t (the dimensions are
  // positive, see construct_gf_collection)
  int64_t num_tiles = 1;
  for (const auto dimension : gc.grid_dimensions_) {
    num_tiles *= dimension;
    if (std::numeric_limits<tileidx_t>::max() < num_tiles)
      throw std::invalid_argument("Too many tiles in the grid");
  }

  const auto num_splits =
      grid_parameters.compute_splits_
          ? compute_minimal_splits<CoordT>(
                grid_parameters.expected_total_nodes_,
                std::accumulate(gc.grid_dimensions_.cbegin(),
                                gc.grid_dimensions_.cend(), 1,
                                std::multiplies<tileidx_t>{}),
                grid_parameters.expected_nodes_per_leaf_, gc.ctc_.shape_)
          : grid_parameters.num_splits_;

  if (max_splits<CoordT>(gc.ctc_.shape_) < num_splits)
    throw std::invalid_argument(
        "Too many splits for the tile shape, at most " +
        std::to_string(max_splits<CoordT>(gc.ctc_.shape_)));

  // Node creation counts the leaves of all tiles a rank owns in nodeidx_t;
  // every rank holds the same ownership, so all ranks throw alike
  const auto leaves_per_tile =
      compute_leaves_count<CoordT>(num_splits, gc.ctc_.shape_);
  for (const auto &owned_tiles : rank_tiles_ownership)
    if (std::cmp_less(std::numeric_limits<nodeidx_t>::max() / leaves_per_tile,
                      owned_tiles.size()))
      throw std::invalid_argument(
          "Too many leaves on one rank: " + std::to_string(owned_tiles.size()) +
          " tiles of " + std::to_string(leaves_per_tile) + " leaves");

  state.wrap_geometry_ = gc.wrap_geometry();
  state.gc_array_.clone(gc);

  return num_splits;
}

template <Coordinate CoordT>
void initialize_tile_grid(
    SpatialManagerState &manager, DimensionState<CoordT> &state,
    std::vector<std::set<tileidx_t>> &&rank_tiles_ownership,
    const GridParameters &grid_parameters) {
  if (is_initialized(manager, state))
    throw std::runtime_error("Cannot generate tile grid more than once");

  const auto num_splits = initialize_grid_parameters(
      manager, state, rank_tiles_ownership, grid_parameters);

  ScopedTimer ggt(manager.rank_timer_registry_, "grid_generation_time");

  state.tile_grid_ = generate_tile_grid(state.gc_array_);

  ggt.stop();

  ScopedTimer got(manager.rank_timer_registry_, "grid_ownership_time");

  manager.grid_neighborhood_.set_tile_ownership(std::move(rank_tiles_ownership),
                                                state.tile_grid_);

  got.stop();

  ScopedTimer gst(manager.rank_timer_registry_, "grid_splitting_time");

  split_tiles_in_grid(state.tile_grid_,
                      *manager.grid_neighborhood_.locally_owned_tiles_,
                      num_splits);

  gst.stop();

  ScopedTimer gnt(manager.rank_timer_registry_, "grid_node_collections_time");

  initialize_local_grid_node_collection(
      state.grid_collection_, *manager.grid_neighborhood_.locally_owned_tiles_,
      state.tile_grid_);
  state.initialized_ = true;

  gnt.stop();

  ScopedTimer ct(manager.rank_timer_registry_, "cleanup_time");

  state.gc_array_.clear();
}

template <Coordinate CoordT>
NodeCountVector
distribute_nodes_in_grid(SpatialManagerState &manager,
                         DimensionState<CoordT> &state,
                         const largenodeidx_t num_nodes,
                         const std::optional<std::set<tileidx_t>> &target_tiles,
                         const DISTRIBUTION_MODE distribution_mode) {
  throw_if_not_initialized(manager, state);

  ScopedTimer ndt(manager.rank_timer_registry_, "node_distribution_time");

  // The arguments are checked where they are used, before any random number
  // is drawn, so the flag is set only once the call succeeded
  auto [node_counts_per_rank, tiled_node_counts_per_rank] =
      distribute_node_counts_in_grid(
          num_nodes, target_tiles, state.tile_grid_, manager.grid_neighborhood_,
          manager.random_manager_, distribution_mode);
  manager.rng_used_ = true;

  state.temp_node_generation_data_.emplace_front(
      std::move(tiled_node_counts_per_rank));

  return node_counts_per_rank;
}

template <Coordinate CoordT>
std::pair<NodeCountVector, std::vector<space_t>>
insert_positions_in_grid(SpatialManagerState &manager,
                         DimensionState<CoordT> &state, const dim_t dimensions,
                         const std::span<const space_t> &coordinates) {
  throw_if_not_initialized(manager, state);

  if (dimensions != CoordT::D || coordinates.size() % CoordT::D != 0)
    throw std::invalid_argument("Invalid positions to insert");
  // Node counts per rank, tile and leaf stay below the nodeidx_t maximum
  if (!std::cmp_less(coordinates.size() / CoordT::D,
                     std::numeric_limits<nodeidx_t>::max()))
    throw std::invalid_argument(
        "Too many positions to insert, fewer than " +
        std::to_string(std::numeric_limits<nodeidx_t>::max()) + " allowed");

  ScopedTimer nit(manager.rank_timer_registry_, "node_insertion_time");

  std::deque<CoordT> coords;
  auto read_it = coordinates.begin();
  for (std::size_t index = 0; index < coordinates.size(); index += CoordT::D)
    coords.emplace_back(CoordT::copy_from_vec(read_it));

  const auto num_positions = coords.size();
  auto [node_counts_per_rank, tiled_node_counts_per_rank, tiled_coord_map] =
      insert_node_positions_in_grid(coords, state.tile_grid_,
                                    manager.grid_neighborhood_,
                                    manager.random_manager_);
  // Random numbers are drawn only to share the positions of a tile among its
  // owners, so an insertion that places no position leaves the RNG settings
  // open. The positions are the same on every rank, and so is the decision.
  if (coords.size() < num_positions)
    manager.rng_used_ = true;

  state.temp_node_insertion_data_.emplace_front(
      std::move(tiled_node_counts_per_rank), std::move(tiled_coord_map));

  std::vector<space_t> leftovers(coords.size() * CoordT::D);
  auto lt_it = leftovers.begin();
  for (const auto &coord : coords)
    coord.copy_to_vec(lt_it);

  return std::make_pair(std::move(node_counts_per_rank), std::move(leftovers));
}

template <Coordinate CoordT>
std::size_t
generate_nodes_in_tiles(SpatialManagerState &manager,
                        DimensionState<CoordT> &state,
                        const RankNodeSequenceMap &node_sequences_per_rank,
                        const DISTRIBUTION_MODE distribution_mode) {
  throw_if_not_initialized(manager, state);

  if (state.temp_node_generation_data_.empty())
    throw std::invalid_argument("Incorrect node generation data cache");

  ScopedTimer nct(manager.rank_timer_registry_, "node_consolidation_time");

  auto dist_tns = consolidate_node_sequences_per_tile_per_rank(
      node_sequences_per_rank, state.temp_node_generation_data_.front());
  claim_node_sequences(node_sequences_per_rank, manager.used_node_intervals_);

  const auto index = manager.cached_distributed_tiled_node_sequences_.size();
  const auto &ref =
      manager.cached_distributed_tiled_node_sequences_.emplace_back(
          std::move(dist_tns));

  state.temp_node_generation_data_.pop_front();

  nct.stop();

  ScopedTimer ngt(manager.rank_timer_registry_, "node_generation_time");

  // Set on every rank, also those without local tiles, so the guarded
  // operations are refused consistently across ranks
  manager.rng_used_ = true;
  if (const auto local_tns_it =
          ref.find(manager.grid_neighborhood_.local_rank_);
      local_tns_it != ref.end()) {
    distribute_node_counts_in_tiles(state.grid_collection_,
                                    local_tns_it->second, state.tile_grid_,
                                    manager.random_manager_, distribution_mode);
  }

  return index;
}

template <Coordinate CoordT>
std::size_t
insert_positions_in_tiles(SpatialManagerState &manager,
                          DimensionState<CoordT> &state,
                          const RankNodeSequenceMap &node_sequences_per_rank) {
  throw_if_not_initialized(manager, state);

  if (state.temp_node_insertion_data_.empty())
    throw std::invalid_argument("Incorrect node insertion data cache");

  ScopedTimer nct(manager.rank_timer_registry_, "node_consolidation_time");

  auto dist_tns = consolidate_node_sequences_per_tile_per_rank(
      node_sequences_per_rank, state.temp_node_insertion_data_.front().first);
  claim_node_sequences(node_sequences_per_rank, manager.used_node_intervals_);

  const auto index = manager.cached_distributed_tiled_node_sequences_.size();
  const auto &ref =
      manager.cached_distributed_tiled_node_sequences_.emplace_back(
          std::move(dist_tns));

  nct.stop();

  ScopedTimer ngt(manager.rank_timer_registry_, "node_insertion_time");

  // The sequences matched the counts, so a rank without a sequence has no
  // inserted coordinates
  if (const auto local_tns_it =
          ref.find(manager.grid_neighborhood_.local_rank_);
      local_tns_it != ref.end())
    insert_node_positions_in_tiles(
        state.temp_node_insertion_data_.front().second, state.grid_collection_,
        local_tns_it->second, state.tile_grid_);
  else
    assert(state.temp_node_insertion_data_.front().second.empty());

  state.temp_node_insertion_data_.pop_front();

  return index;
}

template <Coordinate CoordT>
void initialize_mask_parameters(SpatialManagerState &manager,
                                DimensionState<CoordT> &state,
                                const MaskParameters &mask_parameters) {
  ScopedTimer mpt(manager.rank_timer_registry_, "mask_param_time");

  const auto mask_collection = create_mask_collection<CoordT>(
      mask_parameters.mask_blueprint_name_,
      mask_parameters.mask_blueprint_params_,
      mask_parameters.mask_blueprint_offset_, mask_parameters.source_mask_name_,
      mask_parameters.source_mask_origin_, mask_parameters.source_mask_params_,
      mask_parameters.source_mask_offset_, mask_parameters.target_mask_name_,
      mask_parameters.target_mask_origin_, mask_parameters.target_mask_params_,
      mask_parameters.target_mask_offset_, state.mk_registry_);

  state.mc_array_.clone(mask_collection);
}

template <Coordinate CoordT>
void initialize_connection_parameters(
    SpatialManagerState &manager, DimensionState<CoordT> &state,
    const ConnectionParameters &connection_parameters) {
  ScopedTimer cpt(manager.rank_timer_registry_, "conn_param_time");

  auto cg =
      state.cg_registry_.get_creator(connection_parameters.rule_)->create();
  cg.connection_counts_ = connection_parameters.connection_counts_;
  cg.partition_connections_ = connection_parameters.partition_connections_;
  cg.allow_self_connections_ = connection_parameters.allow_self_connections_;
  cg.allow_multiplicity_ = connection_parameters.allow_multiplicity_;

  cg.numeric_functors_.weight_functor_ = construct_numeric_functor(
      connection_parameters.weight_df_name_,
      connection_parameters.weight_df_params_, state.df_registry_,
      connection_parameters.weight_ufs_names_,
      connection_parameters.weight_ufs_params_, state.uf_registry_);

  cg.numeric_functors_.delay_functor_ = construct_numeric_functor(
      connection_parameters.delay_df_name_,
      connection_parameters.delay_df_params_, state.df_registry_,
      connection_parameters.delay_ufs_names_,
      connection_parameters.delay_ufs_params_, state.uf_registry_);

  cg.numeric_functors_.probability_functor_ = construct_numeric_functor(
      connection_parameters.prob_df_name_,
      connection_parameters.prob_df_params_, state.df_registry_,
      connection_parameters.prob_ufs_names_,
      connection_parameters.prob_ufs_params_, state.uf_registry_);

  validate_displacement_dimensions<CoordT>(cg.numeric_functors_);

  if (!cg.check_parameters())
    throw std::invalid_argument("Invalid connection parameters");

  state.cg_array_.clone(cg);
}

template <Coordinate CoordT>
std::pair<std::size_t, const DistributedConnectionInfo *>
compute_spatial_connections(SpatialManagerState &manager,
                            DimensionState<CoordT> &state,
                            const std::size_t source_index,
                            const std::size_t target_index,
                            const MaskParameters &mask_parameters,
                            const ConnectionParameters &connection_parameters) {
  throw_if_not_initialized(manager, state);

  // Unknown population indexes fail before any creator is built
  const auto &dist_tns_source =
      manager.cached_distributed_tiled_node_sequences_.at(source_index);
  const auto &dist_tns_target =
      manager.cached_distributed_tiled_node_sequences_.at(target_index);

  initialize_mask_parameters(manager, state, mask_parameters);
  initialize_connection_parameters(manager, state, connection_parameters);

  // Edge wrap tests the images of each pool tile one period away along every
  // axis. A blueprint whose closest image of some pair could be two periods
  // away would silently lose or misplace that pair, so it is rejected here,
  // before any parallel region and with grid data every rank holds. Source and
  // target masks select nodes at their own positions, not through images. On
  // single-tile triangle and hexagon grids the images are no translations by a
  // period (WrapGeometry::wraps_), so edge wrap is rejected there outright.
  if (connection_parameters.edge_wrap_ && !state.wrap_geometry_.wraps_)
    throw std::invalid_argument("Edge wrap is not available on single-tile "
                                "triangle and hexagon grids");
  const auto mask_collection = state.mc_array_.get_local_thread_item();
  if (connection_parameters.edge_wrap_ && mask_collection->has_blueprint() &&
      !mask_collection->blueprint_.within_wrap(state.wrap_geometry_))
    throw std::invalid_argument(
        "Mask blueprint reaches too far for the edge-wrap period of the grid");

  ScopedTimer sct(manager.rank_timer_registry_, "spatial_conn_time");

  // The remaining arguments are checked where they are used, before any
  // random number is drawn, so the flag is set only once the call succeeded
  const auto index = manager.cached_connection_maps_.size();
  const auto connection_map = &manager.cached_connection_maps_.emplace_back(
      compute_distributed_spatial_connections(
          dist_tns_source, dist_tns_target, state.tile_grid_,
          manager.grid_neighborhood_, state.grid_collection_, state.mc_array_,
          state.cg_array_, manager.random_manager_, manager.timer_manager_,
          connection_parameters.edge_wrap_,
          connection_parameters.only_neighborhood_));
  manager.rng_used_ = true;

  sct.stop();

  ScopedTimer ct(manager.rank_timer_registry_, "cleanup_time");

  state.mc_array_.clear();
  state.cg_array_.clear();

  return std::make_pair(index, connection_map);
}

template <Coordinate CoordT>
IndexedNodeCoordinates get_nodes(SpatialManagerState &manager,
                                 DimensionState<CoordT> &state,
                                 const std::optional<std::size_t> &index,
                                 const MaskParameters &mask_parameters) {
  throw_if_not_initialized(manager, state);

  const auto *const dist_tns =
      index.has_value()
          ? &manager.cached_distributed_tiled_node_sequences_.at(index.value())
          : nullptr;

  initialize_mask_parameters(manager, state, mask_parameters);

  ScopedTimer sst(manager.rank_timer_registry_, "spatial_slicing_time");

  const auto slice = slice_tiled_node_maps(
      dist_tns, state.tile_grid_, manager.grid_neighborhood_,
      state.grid_collection_, state.mc_array_);

  sst.stop();

  ScopedTimer sct(manager.rank_timer_registry_, "slice_conversion_time");

  IndexedNodeCoordinates res;

  std::size_t total_size = 0;
  for (const auto &leaf_nodes : slice)
    total_size += leaf_nodes.size();

  if (0 < total_size) {
    res.dimensions_ = CoordT::D;
    res.indexes_.resize(total_size);
    res.coordinates_.resize(CoordT::D * total_size);

    std::size_t index = 0;
    for (const auto &leaf_nodes : slice) {
      for (const auto &coord_view : leaf_nodes) {
        res.indexes_[index] = coord_view->first;
        // Component-major layout: all x, then all y (then all z)
        for (dim_t axis = 0; axis < CoordT::D; ++axis)
          res.coordinates_[index + axis * total_size] =
              coord_view->second.component(axis);
        ++index;
      }
    }
  }

  sct.stop();

  ScopedTimer ct(manager.rank_timer_registry_, "cleanup_time");

  state.mc_array_.clear();

  return res;
}

template <Coordinate CoordT>
GridVertexMap get_grid_vertices(SpatialManagerState &manager,
                                DimensionState<CoordT> &state) {
  throw_if_not_initialized(manager, state);

  ScopedTimer gvt(manager.rank_timer_registry_, "grid_vertex_time");

  GridVertexMap grid_vertices;
  grid_vertices.dimensions_ = CoordT::D;

  const auto &locally_owned_tiles =
      *manager.grid_neighborhood_.locally_owned_tiles_;
  if (!locally_owned_tiles.empty()) {
    const auto pos_begin = state.tile_grid_.positions_.cbegin();
    auto owned_pos = pos_begin + *locally_owned_tiles.cbegin();
    grid_vertices.num_tiles_ = locally_owned_tiles.size();
    grid_vertices.leaves_per_tile_ = owned_pos->tile_.leaf_tiles_.size();
    grid_vertices.vertices_per_tile_ = owned_pos->tile_.vertices_.size();
    grid_vertices.vertices_per_leaf_ =
        (*owned_pos->tile_.leaf_tiles_.cbegin())->vertices_.size();

    const auto total_tile_size = grid_vertices.num_tiles_ *
                                 grid_vertices.vertices_per_tile_ *
                                 grid_vertices.dimensions_;
    const auto total_leaf_size =
        grid_vertices.num_tiles_ * grid_vertices.leaves_per_tile_ *
        grid_vertices.vertices_per_leaf_ * grid_vertices.dimensions_;

    if ((0 < total_leaf_size) != (0 < total_tile_size))
      throw std::runtime_error(
          "Error computing vertex vectors during grid vertices export");

    if (0 < total_tile_size) {
      grid_vertices.tile_indexes_.resize(grid_vertices.num_tiles_);
      grid_vertices.tile_vertices_.resize(total_tile_size);
      grid_vertices.leaf_vertices_.resize(total_leaf_size);
      auto ti_it = grid_vertices.tile_indexes_.begin();
      auto tv_it = grid_vertices.tile_vertices_.begin();
      auto lv_it = grid_vertices.leaf_vertices_.begin();

      for (const auto &owned_tile : locally_owned_tiles) {
        (*ti_it++) = owned_tile;
        owned_pos = pos_begin + owned_tile;

        for (const auto &vertex : owned_pos->tile_.vertices_)
          vertex.copy_to_vec(tv_it);

        for (const auto &leaf_ptr : owned_pos->tile_.leaf_tiles_)
          for (const auto &vertex : leaf_ptr->vertices_)
            vertex.copy_to_vec(lv_it);
      }

      if (ti_it != grid_vertices.tile_indexes_.end())
        throw std::runtime_error("Error exporting owned tile indexes");

      if (tv_it != grid_vertices.tile_vertices_.end())
        throw std::runtime_error("Error exporting owned tile vertices");

      if (lv_it != grid_vertices.leaf_vertices_.end())
        throw std::runtime_error("Error exporting owned leaf vertices");
    }
  }

  return grid_vertices;
}

} // namespace impl

dim_t validated_dimensions(const std::size_t dimensions) {
  if (dimensions != 2 && dimensions != 3)
    throw std::invalid_argument("Invalid grid dimensions");
  return static_cast<dim_t>(dimensions);
}

std::unique_ptr<BaseDimensionState>
make_dimension_state(const dim_t dimensions) {
  assert(dimensions == 2 || dimensions == 3);
  if (dimensions == 2)
    return std::make_unique<DimensionState<Coord2D>>();
  return std::make_unique<DimensionState<Coord3D>>();
}
} // namespace

SpatialManagerState::SpatialManagerState(const vp_t local_rank,
                                         const vp_t num_processes)
    : random_manager_(local_rank, num_processes),
      grid_neighborhood_(local_rank, num_processes) {}

void SpatialManagerState::initialize_managers() {
  timer_manager_.initialize();
  random_manager_.initialize();
  rank_timer_registry_ = timer_manager_.get_rank_registry();
}

void SpatialManagerState::throw_if_rng_used(const char *const operation) const {
  if (rng_used_)
    throw std::runtime_error(std::string("Cannot ") + operation +
                             " after random numbers were drawn");
}

SpatialManager::SpatialManager(const std::size_t dimensions)
    : dimensions_(validated_dimensions(dimensions)),
      dimension_state_(make_dimension_state(dimensions_)) {
  state_.initialize_managers();
}

SpatialManager::SpatialManager(const std::size_t dimensions,
                               const vp_t local_rank, const vp_t num_processes)
    : dimensions_(validated_dimensions(dimensions)),
      state_(local_rank, num_processes),
      dimension_state_(make_dimension_state(dimensions_)) {
  state_.initialize_managers();
}

SpatialManager::~SpatialManager() noexcept = default;

template <typename FunctionT>
decltype(auto) SpatialManager::_dispatch(FunctionT &&function) {
  assert(dimensions_ == 2 || dimensions_ == 3);
  if (dimensions_ == 2)
    return function(dynamic_cast<DimensionState<Coord2D> &>(*dimension_state_));
  return function(dynamic_cast<DimensionState<Coord3D> &>(*dimension_state_));
}

template <typename FunctionT>
decltype(auto) SpatialManager::_dispatch(FunctionT &&function) const {
  assert(dimensions_ == 2 || dimensions_ == 3);
  if (dimensions_ == 2)
    return function(
        dynamic_cast<const DimensionState<Coord2D> &>(*dimension_state_));
  return function(
      dynamic_cast<const DimensionState<Coord3D> &>(*dimension_state_));
}

void SpatialManager::set_rng_seed(const rng_seed_t seed) {
  state_.throw_if_rng_used("set the RNG seed");
  state_.random_manager_.set_rng_seed(seed);
}

void SpatialManager::set_rng_type(const std::string &name) {
  state_.throw_if_rng_used("set the RNG type");
  state_.random_manager_.set_rng_type(name);
}

bool SpatialManager::rng_used() const noexcept { return state_.rng_used_; }

const DistributedTiledNodeSequenceMap &
SpatialManager::get_distributed_node_sequence(const std::size_t index) const {
  return state_.cached_distributed_tiled_node_sequences_.at(index);
}

const DistributedConnectionInfo &
SpatialManager::get_connection_map(const std::size_t index) const {
  return state_.cached_connection_maps_.at(index);
}

RecordedTimes SpatialManager::get_timer_data() const {
  return state_.timer_manager_.get_times();
}

void SpatialManager::clear_connection_map(const std::size_t index) {
  state_.cached_connection_maps_.at(index).clear();
}

ConnectionCounts
SpatialManager::get_connection_counts(const std::size_t index) {
  const auto &dci = state_.cached_connection_maps_.at(index);

  ConnectionCounts cc;
  cc.incoming_ranks_ = dci.incoming_connections_.size();
  cc.outgoing_ranks_ = dci.outgoing_connections_.size();

  cc.source_ranks_.resize(cc.incoming_ranks_);
  cc.incoming_counts_.resize(cc.incoming_ranks_);
  cc.target_ranks_.resize(cc.outgoing_ranks_);
  cc.outgoing_counts_.resize(cc.outgoing_ranks_);

  auto sr_it = cc.source_ranks_.begin();
  auto ic_it = cc.incoming_counts_.begin();
  for (const auto &rci : dci.incoming_connections_) {
    (*sr_it++) = rci.first;
    (*ic_it++) = rci.second.total_generated_connections_;
  }
  assert(sr_it == cc.source_ranks_.end() && ic_it == cc.incoming_counts_.end());

  auto tr_it = cc.target_ranks_.begin();
  auto oc_it = cc.outgoing_counts_.begin();
  for (const auto &rci : dci.outgoing_connections_) {
    (*tr_it++) = rci.first;
    (*oc_it++) = rci.second.total_generated_connections_;
  }
  assert(tr_it == cc.target_ranks_.end() && oc_it == cc.outgoing_counts_.end());

  return cc;
}
bool SpatialManager::is_initialized() const {
  return _dispatch(
      [&](const auto &state) { return impl::is_initialized(state_, state); });
}

void SpatialManager::update_num_threads() {
  state_.throw_if_rng_used("update the number of threads");
  _dispatch([](auto &state) { state.prepare_thread_arrays(); });
  state_.initialize_managers();
}

void SpatialManager::initialize_tile_grid(
    std::vector<std::set<tileidx_t>> &&rank_tiles_ownership,
    const GridParameters &grid_parameters) {
  _dispatch([&](auto &state) {
    impl::initialize_tile_grid(state_, state, std::move(rank_tiles_ownership),
                               grid_parameters);
  });
}

NodeCountVector SpatialManager::distribute_nodes_in_grid(
    const largenodeidx_t num_nodes,
    const std::optional<std::set<tileidx_t>> &target_tiles,
    const uint8_t distribution_mode) {
  const auto mode = get_distribution_mode(distribution_mode);
  return _dispatch([&](auto &state) {
    return impl::distribute_nodes_in_grid(state_, state, num_nodes,
                                          target_tiles, mode);
  });
}

std::pair<NodeCountVector, std::vector<space_t>>
SpatialManager::insert_positions_in_grid(
    const dim_t dimensions, const std::span<const space_t> &coordinates) {
  return _dispatch([&](auto &state) {
    return impl::insert_positions_in_grid(state_, state, dimensions,
                                          coordinates);
  });
}

std::size_t SpatialManager::generate_nodes_in_tiles(
    const RankNodeSequenceMap &node_sequences_per_rank,
    const uint8_t distribution_mode) {
  const auto mode = get_distribution_mode(distribution_mode);
  return _dispatch([&](auto &state) {
    return impl::generate_nodes_in_tiles(state_, state, node_sequences_per_rank,
                                         mode);
  });
}

std::size_t SpatialManager::insert_positions_in_tiles(
    const RankNodeSequenceMap &node_sequences_per_rank) {
  return _dispatch([&](auto &state) {
    return impl::insert_positions_in_tiles(state_, state,
                                           node_sequences_per_rank);
  });
}

std::pair<std::size_t, const DistributedConnectionInfo *>
SpatialManager::compute_spatial_connections(
    const std::size_t source_index, const std::size_t target_index,
    const MaskParameters &mask_parameters,
    const ConnectionParameters &connection_parameters) {
  return _dispatch([&](auto &state) {
    return impl::compute_spatial_connections(state_, state, source_index,
                                             target_index, mask_parameters,
                                             connection_parameters);
  });
}

IndexedNodeCoordinates
SpatialManager::get_nodes(const std::optional<std::size_t> &index,
                          const MaskParameters &mask_parameters) {
  return _dispatch([&](auto &state) {
    return impl::get_nodes(state_, state, index, mask_parameters);
  });
}

GridVertexMap SpatialManager::get_grid_vertices() {
  return _dispatch(
      [&](auto &state) { return impl::get_grid_vertices(state_, state); });
}
} // namespace sapi
