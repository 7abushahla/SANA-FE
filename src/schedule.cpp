// Copyright (c) 2026 - The University of Texas at Austin
//  This work was produced under contract #2317831 to National Technology and
//  Engineering Solutions of Sandia, LLC which is under contract
//  No. DE-NA0003525 with the U.S. Department of Energy.
// schedule.hpp: Schedule global order of messages on a neuromorphic chip
//  The schedule then determines on-chip timing and predicts run-time.
//  The scheduler maintains a priority queue of messages and accounts for
//  message generation delays, receiving delays and network delays. Generation
//  and receive delays are calculated earlier in sim.cpp. To calculate
//  network delays accurately, keep track of predicted NoC state by counting
//  the numbers of messages that are travelling through routes / flows at
//  different times
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional> // For std::reference_wrapper
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <booksim_lib.hpp>

#include "chip.hpp"
#include "message.hpp"
#include "print.hpp"
#include "schedule.hpp"
#include "timestep.hpp"

// Performance critical code, so don't add a ton of extra bounds checking. There
//  may be a better/safer way to do this, for now, disable this linter noise
// NOLINTBEGIN(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)

namespace
{
sanafe::TimingModelFunc get_model_function(sanafe::TimingModel model)
{
    switch (model)
    {
    case sanafe::TimingModel::timing_model_simple:
        return &sanafe::schedule_messages_timestep_simple;
        // Note: You might need to change simple's return type to double to match
    case sanafe::TimingModel::timing_model_detailed:
        return &sanafe::schedule_messages_timestep_detailed;
    case sanafe::TimingModel::timing_model_cycle_accurate:
        return &sanafe::schedule_messages_timestep_cycle;
    default:
        throw std::invalid_argument("Unknown timing model");
    }
}
}

sanafe::NocInfo::NocInfo(const Scheduler &scheduler)
        : noc_width_in_tiles(scheduler.noc_width_in_tiles)
        , noc_height_in_tiles(scheduler.noc_height_in_tiles)
        , core_count(scheduler.core_count)
        , max_cores_per_tile(scheduler.max_cores_per_tile)
{
    messages_received = std::vector<sanafe::MessageFifo>(core_count);
    received_in_order = std::vector<bool>(core_count, true);
    core_finished_receiving = std::vector<double>(core_count);
    if ((scheduler.chip_width_in_tiles > 0UL) &&
            (scheduler.chip_crossing_latency > 0.0))
    {
        // Two links (east and west) for each boundary between chips, all free
        //  at the start of the time step
        const size_t chips =
                noc_width_in_tiles / scheduler.chip_width_in_tiles;
        boundary_link_free = std::vector<double>(2UL * (chips - 1UL), 0.0);
    }
}

double sanafe::schedule_messages_timestep_simple(
        TimestepHandle &ts, Scheduler &scheduler)
{
    // Simple analytical model, that takes the maximum of either neuron or
    //  message processing for each core, and takes the maximum latency of
    //  any core in the design.
    //
    // This scheduler is extremely simple and therefore fast (also easily run
    //  in parallel), however, it won't capture any network interactions or
    //  resource contention.
    //
    // Over several chips with a crossing latency, each message that crosses
    //  boundaries is delayed by one crossing latency per boundary, and the
    //  serial link of each boundary and direction is a further resource. Its
    //  busy time is the crossing latency times the messages that cross it,
    //  and the time step lasts at least as long as its busiest link.
    Timestep &ts_data = ts.get();
    const size_t cores = ts_data.messages.size();
    std::vector<double> neuron_processing_latencies(cores, 0.0);
    std::vector<double> message_processing_latencies(cores, 0.0);
    const size_t chip_width = scheduler.chip_width_in_tiles;
    const double crossing_latency = scheduler.chip_crossing_latency;
    const bool boundary_links = (chip_width > 0UL) && (crossing_latency > 0.0);
    // Entry 2b is the eastward link of boundary b, entry 2b + 1 its westward
    //  link, as in NocInfo::boundary_link_free
    std::vector<double> boundary_link_busy;
    if (boundary_links)
    {
        const size_t chips = scheduler.noc_width_in_tiles / chip_width;
        boundary_link_busy = std::vector<double>(2UL * (chips - 1UL), 0.0);
    }
    for (size_t sending_core = 0; sending_core < ts_data.messages.size();
            ++sending_core)
    {
        std::list<Message> &q = ts_data.messages.at(sending_core);
        for (Message &m : q)
        {
            neuron_processing_latencies[sending_core] += m.generation_delay;
            message_processing_latencies[m.dest_core_id] += m.processing_delay;
            // Update message delays using very simple timing model
            m.blocking_delay = 0.0; // No blocking modeled
            m.network_delay = m.min_hop_delay;
            if (boundary_links && !m.placeholder)
            {
                const size_t src_chip = m.src_x / chip_width;
                const size_t dest_chip = m.dest_x / chip_width;
                size_t crossings = 0UL;
                if (src_chip < dest_chip)
                {
                    for (size_t b = src_chip; b < dest_chip; ++b)
                    {
                        boundary_link_busy[2UL * b] += crossing_latency;
                    }
                    crossings = dest_chip - src_chip;
                }
                else if (src_chip > dest_chip)
                {
                    for (size_t b = src_chip; b > dest_chip; --b)
                    {
                        boundary_link_busy[(2UL * (b - 1UL)) + 1UL] +=
                                crossing_latency;
                    }
                    crossings = src_chip - dest_chip;
                }
                m.network_delay = m.min_hop_delay +
                        (static_cast<double>(crossings) * crossing_latency);
            }
        }
    }

    const double max_message_processing =
            *std::max_element(message_processing_latencies.begin(),
                    message_processing_latencies.end());
    const double max_neuron_processing =
            *std::max_element(neuron_processing_latencies.begin(),
                    neuron_processing_latencies.end());

    if (boundary_links)
    {
        const double max_link_busy = boundary_link_busy.empty()
                ? 0.0
                : *std::max_element(boundary_link_busy.begin(),
                          boundary_link_busy.end());
        ts_data.sim_time = std::max({max_message_processing,
                max_neuron_processing, max_link_busy});
    }
    else
    {
        ts_data.sim_time =
                std::max(max_message_processing, max_neuron_processing);
    }
    // Account for fixed costs per timestep e.g., house-keeping or global sync
    ts_data.sim_time += scheduler.timestep_sync_delay;
    scheduler.timesteps_to_write.push(ts);

    return ts_data.sim_time;
}

double sanafe::schedule_messages_timestep_cycle(
        TimestepHandle &ts, Scheduler &scheduler)
{
    // Cycle-accurate (NoC)-based timing model for highly accurate network
    //  simulation, using external simulator Booksim 2. This is the most
    //  accurate model, but is probably too slow for meaningful design-space
    //  exploration (about 1000x/100x slower than the simple/detailed models).
    //  The timings within each core's pipeline is predictible, but network
    //  effects are more complex. Booksim 2 has been developed in Stanford and
    //  accurately models the transactions happening within an NoC [Jiang 2013]
    //
    // The version of Booksim 2 used here has had substantial modifications,
    //  including a new static library interface (instead of being standalone)
    Timestep &ts_data = ts.get();
    for (auto &core_messages : ts_data.messages)
    {
        for (auto &message : core_messages)
        {
            if (message.mid == placeholder_mid)
            {
                std::pair<std::string, int> src_neuron =
                        std::make_pair(message.src_neuron_group_id,
                                static_cast<int>(message.src_neuron_offset));
                std::pair<int, int> src_hw =
                        std::make_pair(static_cast<int>(message.src_tile_id),
                                static_cast<int>(message.src_core_offset));

                booksim_create_processing_event(
                        static_cast<int>(message.timestep),
                        std::move(src_neuron), std::move(src_hw),
                        message.generation_delay);
            }
            else
            {
                std::pair<std::string, int> src_neuron =
                        std::make_pair(message.src_neuron_group_id,
                                static_cast<int>(message.src_neuron_offset));
                std::pair<int, int> src_hw =
                        std::make_pair(static_cast<int>(message.src_tile_id),
                                static_cast<int>(message.src_core_offset));
                std::pair<int, int> dest_hw =
                        std::make_pair(static_cast<int>(message.dest_tile_id),
                                static_cast<int>(message.dest_core_offset));

                booksim_create_spike_event(static_cast<int>(message.timestep),
                        std::move(src_neuron), std::move(src_hw),
                        std::move(dest_hw), message.generation_delay,
                        message.processing_delay);
            }
        }
    }

    // Messages have been sent to the library, so now just execute the
    //  simulation and return simulated time
    TRACE1(SCHEDULER, "Running Booksim2 simulation\n");
    const double booksim_time = booksim_run(scheduler.booksim_config);
    booksim_close();

    ts_data.sim_time = booksim_time;
    // Account for fixed costs per timestep e.g., house-keeping or global sync
    ts_data.sim_time += scheduler.timestep_sync_delay;
    scheduler.timesteps_to_write.push(ts);

    return ts_data.sim_time;
}

void sanafe::schedule_create_threads(
        Scheduler &scheduler, const int scheduler_thread_count)
{
    TRACE1(CHIP, "Creating %d scheduler threads\n", scheduler_thread_count);
    for (int thread_id = 0; thread_id < scheduler_thread_count; thread_id++)
    {
        TRACE1(CHIP, "Created scheduler thread:%d\n", thread_id);
        scheduler.scheduler_threads.emplace_back(
                &schedule_messages_thread, std::ref(scheduler), thread_id);
    }
}

// **** Detailed scheduler implementation ****
void sanafe::schedule_messages(TimestepHandle &ts, Scheduler &scheduler,
        std::shared_ptr<BookSimConfig> config)
{
    scheduler.booksim_config = config;
    if (scheduler.scheduler_threads.empty())
    {
        const sanafe::TimingModelFunc timing_model =
                get_model_function(scheduler.timing_model);
        timing_model(ts, scheduler);
    }
    else
    {
        // Make sure the timestep queue stays within sensible size bounds
        while (scheduler.timesteps_to_schedule.size() > max_buffered_timesteps)
        {
            TRACE1(SCHEDULER, "Warning: Timestep queue full (%zu>%zu)\n",
                    scheduler.timesteps_to_schedule.size(),
                    max_buffered_timesteps);
        }
        TRACE1(SCHEDULER, "Pushing timestep:%ld to be scheduled\n",
                ts->timestep);
        scheduler.timesteps_to_schedule.push(ts);
        return;
    }
}

double sanafe::schedule_messages_timestep_detailed(
        TimestepHandle &ts, Scheduler &scheduler)
{
    // Schedule the global order of messages using a semi-analytical timing
    //  model. This sits in between the complexity of the simple and
    //  cycle-accurate model, capturing some but not all network effects. This
    //  takes a vector containing a list of messages per core, and scheduler
    //  parameters (mostly NoC configuration parameters). Returns the timestamp
    //  of the last scheduled event, i.e., the total time-step delay
    MessagePriorityQueue priority;
    NocInfo noc(scheduler);
    double last_timestamp = 0.0;
    Timestep &ts_data = ts.get();

    auto messages_sent_per_core = schedule_init_message_queues(ts_data, noc);
    std::vector<MessageFifo> scheduled_messages_per_core(noc.core_count);

    priority = schedule_init_timing_priority(messages_sent_per_core);

    // Each core has a queue of received messages. A structure tracks how
    //  many in-flight messages are in the NoC and occupy each tile. We
    //  track the number of messages passing through each tile at
    //  the point of sending, and the average processing delay of
    //  all of those messages. When a message is added or removed from the
    //  NoC we update the average counts.
    TRACE1(SCHEDULER, "Scheduling global order of messages.\n");
    while (!priority.empty())
    {
        // Get the core's queue with the earliest simulation time
        Message m = priority.top();
        priority.pop();
        last_timestamp = std::max(last_timestamp, m.sent_timestamp);

        // Update the Network-on-Chip state
        noc_update_all_tracked_messages(m.sent_timestamp, noc);

        if (!m.placeholder)
        {
            schedule_handle_message(m, scheduler, noc);
            last_timestamp = std::max(last_timestamp, m.processed_timestamp);
        }
        // Else messages without a destination (neuron) are placeholders.
        //  Dummy messages account for processing time that does not
        //  result in any spike messages.

        // Get the next message for this core
        const size_t src_core = m.src_core_id;
        if (!messages_sent_per_core[src_core].empty())
        {
            const double next_sent_timestamp = schedule_push_next_message(
                    messages_sent_per_core, priority, m);
            last_timestamp = std::max(last_timestamp, next_sent_timestamp);
        }
        else
        {
            TRACE1(SCHEDULER, "\tCore finished simulating\n");
        }

        // Push the updated message with its delays and timestamps set
        scheduled_messages_per_core[src_core].emplace_back(m);

#ifdef DEBUG
        // Print contents of priority queue. Because of how the queue works,
        //  to view all elements we need to copy and pop off elements
        auto view = priority;
        INFO("***\n");
        while (const Message &curr = view.pop())
        {
            INFO("m:%e\n", curr.sent_timestamp);
        }
        INFO("***\n");
        INFO("Priority size:%zu\n", priority.size());
#endif
    }
    TRACE1(SCHEDULER, "Scheduler finished.\n");

    // Account for fixed costs per timestep e.g., house-keeping or global sync
    ts_data.sim_time = last_timestamp + scheduler.timestep_sync_delay;

    // Update all messages with delays and timestamps set
    ts_data.messages = std::move(scheduled_messages_per_core);
    scheduler.timesteps_to_write.push(ts);

    return ts_data.sim_time;
}

std::vector<sanafe::MessageFifo> sanafe::schedule_init_message_queues(
        const Timestep &ts, NocInfo &noc)
{
    const size_t total_links = noc.noc_height_in_tiles *
            noc.noc_width_in_tiles *
            (sanafe::ndirections + noc.max_cores_per_tile);
    noc.message_density = std::vector<double>(total_links, 0.0);

    // Return a local copy of the per-core messages
    return ts.messages;
}

void sanafe::schedule_handle_message(
        Message &m, const Scheduler &scheduler, NocInfo &noc)
{
    TRACE1(SCHEDULER, "Processing message for nid:%s.%zu\n",
            m.src_neuron_group_id.c_str(), m.src_neuron_offset);
    TRACE1(SCHEDULER, "Send delay:%e\n", m.generation_delay);
    TRACE1(SCHEDULER, "Receive delay:%e\n", m.processing_delay);
    const size_t dest_core = m.dest_core_id;
    // Figure out if we are able to send a message into the
    //  network i.e., is the route to the dest core
    //  saturated and likely to block? Sum along the route
    //  and see the density of messages along all links.
    m.messages_along_route = noc.calculate_route_congestion(m);
    const auto path_capacity =
            static_cast<double>((m.hops + 1UL) * scheduler.buffer_size);

    if (m.messages_along_route > path_capacity)
    {
        // Use heuristic for estimating delay based on route congestion,
        //  path capacity in messages and the mean delay per message
        m.blocking_delay = (m.messages_along_route - path_capacity) *
                noc.mean_in_flight_receive_delay;
        m.sent_timestamp += m.blocking_delay;
    }
    else
    {
        m.blocking_delay = 0.0; // Path isn't at capacity; no blocking
    }

    const double congestion_delay = m.messages_along_route *
            noc.mean_in_flight_receive_delay /
            (static_cast<double>(m.hops) + 1.0);
    TRACE1(SCHEDULER, "Path capacity:%lf messages:%lf congestion delay:%e\n",
            path_capacity, m.messages_along_route, congestion_delay);

    // Update the messages timestamps, both when the message is received and
    //  when the receiving core has finished processing it. Over several
    //  chips with a crossing latency, the message first passes the serial
    //  links of the boundaries on its route
    if ((scheduler.chip_width_in_tiles > 0UL) &&
            (scheduler.chip_crossing_latency > 0.0))
    {
        m.network_delay = noc.cross_boundaries(m,
                                  scheduler.chip_crossing_latency,
                                  scheduler.chip_width_in_tiles) +
                std::max(m.min_hop_delay, congestion_delay);
    }
    else
    {
        m.network_delay = std::max(m.min_hop_delay, congestion_delay);
    }
    const double earliest_received_time = m.sent_timestamp + m.network_delay;
    m.received_timestamp = std::max(
            noc.core_finished_receiving[dest_core], earliest_received_time);

    noc.core_finished_receiving[dest_core] = std::max(
            (noc.core_finished_receiving[dest_core] + m.processing_delay),
            (earliest_received_time + m.processing_delay));
    m.processed_timestamp = noc.core_finished_receiving[dest_core];

    // Now, push the message into the right receiving queue. Calculate the
    //  network delay and when the message is received
    m.in_noc = true;
    MessageFifo &received = noc.messages_received[dest_core];
    if (received.empty())
    {
        noc.received_in_order[dest_core] = true;
    }
    else if (!(m.received_timestamp >= received.back().received_timestamp))
    {
        // Received before the core's last message, or NaN
        noc.received_in_order[dest_core] = false;
    }
    received.push_back(m);
    noc_update_message_tracking(m, noc, true);
}

double sanafe::schedule_push_next_message(
        std::vector<MessageFifo> &messages_sent_per_core,
        MessagePriorityQueue &priority, const Message &current_message)
{
    auto &q = messages_sent_per_core[current_message.src_core_id];
    Message &next_message = q.front();

    // If applicable, schedule this next message immediately
    //  after the current message finishes sending
    next_message.sent_timestamp =
            current_message.sent_timestamp + next_message.generation_delay;
    priority.push(next_message);

    // Record the latest timestamp before deleting the copy of the message
    const double last_timestamp = next_message.sent_timestamp;
    q.pop_front();

    return last_timestamp;
}

void sanafe::noc_update_all_tracked_messages(const double t, NocInfo &noc)
{
    // Remove every message fully received by time t from the tracked NoC
    //  state, in ascending core order and in insertion order within a core.
    //  While processing delays are finite and nonnegative, a core's received
    //  timestamps never decrease in insertion order, so its leaving messages
    //  are a prefix of its list and only that prefix is visited. A core whose
    //  list was ever out of order (a negative or NaN delay) keeps the scan of
    //  its whole list, so the removals and their order never rest on that
    //  argument.
    for (size_t core = 0; core < noc.messages_received.size(); ++core)
    {
        MessageFifo &q = noc.messages_received[core];
        if (q.empty())
        {
            continue;
        }
        auto leaves = [&](Message &m) -> bool {
            if (m.in_noc && (t >= m.received_timestamp))
            {
                m.in_noc = false;
                noc_update_message_tracking(m, noc, false);
                TRACE1(SCHEDULER, "Removing message mid:%ld\n", m.mid);
                return true; // Remove this message
            }
            return false; // Keep this message
        };
        if (noc.received_in_order[core])
        {
            while (!q.empty() && leaves(q.front()))
            {
                q.pop_front();
            }
        }
        else
        {
            q.remove_if(leaves);
        }
    }
}

void sanafe::noc_update_message_tracking(
        const Message &m, NocInfo &noc, const bool entering_noc)
{
    // Update the tracked state of the NoC, accounting for a single message
    //  either entering or leaving the NoC (message_in)
    noc.update_message_density(m, entering_noc);
    noc.update_rolling_averages(m, entering_noc);
#if (DEBUG_LEVEL_SCHEDULER > 0)
    INFO("Message density:");
    for (auto &val : noc.message_density)
    {
        printf("%.2lf,", val);
    }
    printf("\n");
#endif
    TRACE1(SCHEDULER, "Mean receive delay:%e\n",
            noc.mean_in_flight_receive_delay);
    TRACE1(SCHEDULER, "Messages:%ld\n", noc.messages_in_noc);
}

sanafe::MessagePriorityQueue sanafe::schedule_init_timing_priority(
        std::vector<MessageFifo> &message_queues_per_core)
{
    MessagePriorityQueue priority;

    TRACE1(SCHEDULER, "Initializing priority queue.\n");
    for (auto &message_queue : message_queues_per_core)
    {
        // Initialize each per-core queue with the first message for that core
        //  We use priority queues so that we can sort by simulation time and
        //  always pop the next timing event
        if (!message_queue.empty()) // messages
        {
            Message message = message_queue.front();
            message_queue.pop_front();
            message.sent_timestamp = message.generation_delay;
            priority.push(message);
        }
        else
        {
            TRACE1(SCHEDULER, "No messages for core\n");
        }
    }

    return priority;
}

void sanafe::NocInfo::update_rolling_averages(
        const Message &message, const bool entering_noc)
{
    if (entering_noc)
    {
        // Message entering NoC
        mean_in_flight_receive_delay +=
                (message.processing_delay - mean_in_flight_receive_delay) /
                (static_cast<double>(messages_in_noc) + 1.0);
        messages_in_noc++;
    }
    else
    {
        // Message leaving the NoC
        if (messages_in_noc > 1)
        {
            mean_in_flight_receive_delay +=
                    (mean_in_flight_receive_delay - message.processing_delay) /
                    (static_cast<double>(messages_in_noc) - 1.0);
        }
        else
        {
            mean_in_flight_receive_delay = 0.0;
        }

        messages_in_noc--;
    }
}

void sanafe::NocInfo::update_message_density(
        const Message &message, const bool entering_noc)
{
    // Start with some sanity checks
    if ((message.src_x > noc_width_in_tiles) ||
            (message.dest_x > noc_width_in_tiles))
    {
        INFO("Error: Message x > noc width. Fix the NoC dimensions in the arch "
             "description.\n");
        throw std::runtime_error("Message x > NoC width");
    }
    if ((message.src_y > noc_height_in_tiles) ||
            (message.dest_y > noc_height_in_tiles))
    {
        INFO("Error: message y > noc width. Fix the NoC dimensions in the arch "
             "description.\n");
        throw std::runtime_error("Message y > NoC height");
    }

    // Adjust by dividing by the total number of links along the path, also
    //  including the output link at the sending core and input link at the
    //  receiving core, i.e. the hops plus 2. The total sum of the added
    //  densities along the path should equal one for one new message.
    constexpr double input_plus_output_link = 2.0;
    double adjust = (1.0 /
            (input_plus_output_link + static_cast<double>(message.hops)));

    if (!entering_noc)
    {
        // Remove message from NoC
        adjust *= -1.0;
    }

    auto [x_increment, y_increment] = get_route_xy_increments(message);
    size_t prev_direction = sanafe::ndirections + (message.src_core_offset);
    for (size_t x = message.src_x; x != message.dest_x; x += x_increment)
    {
        const int direction = (x_increment > 0) ? sanafe::east : sanafe::west;
        if (x == message.src_x)
        {
            const size_t link = sanafe::ndirections + (message.src_core_offset);
            message_density[idx(x, message.src_y, link)] += adjust;
        }
        else
        {
            message_density[idx(x, message.src_y, direction)] += adjust;
        }
        prev_direction = direction;
    }
    for (size_t y = message.src_y; y != message.dest_y; y += y_increment)
    {
        const int direction = (y_increment > 0) ? sanafe::north : sanafe::south;
        if ((message.src_x == message.dest_x) && (y == message.src_y))
        {
            const size_t link = sanafe::ndirections + message.src_core_offset;
            message_density[idx(message.dest_x, y, link)] += adjust;
        }
        else
        {
            message_density[idx(message.dest_x, y, prev_direction)] += adjust;
        }

        prev_direction = direction;
    }

    if ((message.src_x == message.dest_x) && (message.src_y == message.dest_y))
    {
        const size_t link = sanafe::ndirections + (message.src_core_offset);
        message_density[idx(message.dest_x, message.dest_y, link)] += adjust;
    }
    else
    {
        message_density[idx(message.dest_x, message.dest_y, prev_direction)] +=
                adjust;
    }
}

double sanafe::NocInfo::calculate_route_congestion(const Message &m) const
{
    // Calculate the total flow density as a metric for route congestion along a
    //  spike message's route. This is given by the sum of the densities, for
    //  all links the message will travel i.e., the message path. Note that we
    //  calculate the path assuming a dimension-order routing scheme.
    auto [x_increment, y_increment] = get_route_xy_increments(m);
    double flow_density = 0.0;

    size_t prev_direction = sanafe::ndirections + (m.src_core_offset);
    for (size_t x = m.src_x; x != m.dest_x; x += x_increment)
    {
        const int direction = (x_increment > 0) ? sanafe::east : sanafe::west;
        if (x == m.src_x)
        {
            const size_t link = sanafe::ndirections + m.src_core_offset;
            flow_density += message_density[idx(x, m.src_y, link)];
        }
        else
        {
            flow_density += message_density[idx(x, m.src_y, direction)];
        }
        prev_direction = direction;
    }

    for (size_t y = m.src_y; y != m.dest_y; y += y_increment)
    {
        const int direction = (y_increment > 0) ? sanafe::north : sanafe::south;
        if (m.src_x == m.dest_x && y == m.src_y)
        {
            const size_t link = sanafe::ndirections + m.src_core_offset;
            flow_density += message_density[idx(m.dest_x, y, link)];
        }
        else
        {
            flow_density += message_density[idx(m.dest_x, y, prev_direction)];
        }
        prev_direction = direction;
    }
    // Handle the last (destination) tile
    if ((m.src_x == m.dest_x) && (m.src_y == m.dest_y))
    {
        const size_t link = sanafe::ndirections + m.src_core_offset;
        flow_density += message_density[idx(m.dest_x, m.dest_y, link)];
    }
    else
    {
        flow_density +=
                message_density[idx(m.dest_x, m.dest_y, prev_direction)];
    }

#ifndef NDEBUG
    constexpr double epsilon = 0.1; // In case density is very slightly below 0
#endif
    assert(flow_density >= (-epsilon));
    return flow_density;
}

double sanafe::NocInfo::cross_boundaries(
        const Message &m, const double latency, const size_t chip_width)
{
    // Return the time a message spends at the boundaries between chips on
    //  its route. Each boundary has one serial link per direction for the
    //  whole edge of the chip. The message enters the first link of its route
    //  at its send time, after any blocking delay. It waits until the link is
    //  free and then holds it for the crossing latency. It passes every
    //  boundary of its route in order, so the next link is entered when the
    //  previous one is left. The on-chip delay of the route is added after
    //  the last link. The chips lie in a row, so the boundaries depend on x
    //  alone.
    //
    // A link serves messages in the order the scheduler handles them and
    //  keeps only the time at which it is next free, so it does not use idle
    //  gaps. A message that reserves a later link on a route over several
    //  boundaries, or a blocked message whose send time moved, can make a
    //  message handled after it wait behind it while the link sits idle. This
    //  biases the modeled time upward.
    //
    // While it waits, the message stays in flight on its on-chip route by
    //  the existing density rule, entering the tracked NoC state at once and
    //  leaving it when received. A wait at a link delays the message's
    //  arrival. While processing delays are finite and nonnegative, a
    //  destination core's received timestamps still never decrease in
    //  insertion order, since each is at least the time the core finished
    //  receiving its previous message. The in-flight bookkeeping is therefore
    //  unchanged.
    double t = m.sent_timestamp;
    const size_t src_chip = m.src_x / chip_width;
    const size_t dest_chip = m.dest_x / chip_width;
    if (src_chip < dest_chip)
    {
        // Eastward over boundaries src_chip to dest_chip - 1
        for (size_t b = src_chip; b < dest_chip; ++b)
        {
            const double link_free = boundary_link_free[2UL * b];
            t = std::max(link_free, t) + latency;
            boundary_link_free[2UL * b] = t;
        }
    }
    else if (src_chip > dest_chip)
    {
        // Westward over boundaries src_chip - 1 down to dest_chip
        for (size_t b = src_chip; b > dest_chip; --b)
        {
            const size_t link = (2UL * (b - 1UL)) + 1UL;
            const double link_free = boundary_link_free[link];
            t = std::max(link_free, t) + latency;
            boundary_link_free[link] = t;
        }
    }

    return t - m.sent_timestamp;
}

std::pair<int, int> sanafe::NocInfo::get_route_xy_increments(
        const Message &m) noexcept
{
    const int x_increment = (m.src_x < m.dest_x) ? 1 : -1;
    const int y_increment = (m.src_y < m.dest_y) ? 1 : -1;

    return std::make_pair(x_increment, y_increment);
}

void sanafe::schedule_messages_thread(
        Scheduler &scheduler, [[maybe_unused]] const int thread_id)
{
    while (!scheduler.should_stop)
    {
        TimestepHandle ts;
        const bool got_ts = scheduler.timesteps_to_schedule.pop(ts);
        if (got_ts)
        {
            TRACE1(SCHEDULER, "tid:%d Scheduling ts:%ld sz:%zu\n", thread_id,
                    ts->timestep, scheduler.timesteps_to_schedule.size());
            const TimingModelFunc timing_model =
                    get_model_function(scheduler.timing_model);
            timing_model(ts, scheduler);
        }
    }

    TRACE1(SCHEDULER, "Scheduler thread tid:%d terminating gracefully\n",
            thread_id);
}

void sanafe::schedule_stop_all_threads(Scheduler &scheduler)
{
    TRACE1(SCHEDULER, "Stopping all scheduling threads.\n");
    scheduler.timesteps_to_schedule.wait_until_empty();
    TRACE1(SCHEDULER, "All messages scheduled so terminate threads.\n");
    scheduler.should_stop = true;
    scheduler.timesteps_to_schedule.set_terminate();
    scheduler.timesteps_to_write.set_terminate();

    // This function is blocking i.e., waits for all workers to finish
    for (auto &thread : scheduler.scheduler_threads)
    {
        if (thread.joinable())
        {
            thread.join();
        }
    }

    TRACE1(SCHEDULER, "All threads stopped successfully.\n");
}

// NOLINTEND(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
