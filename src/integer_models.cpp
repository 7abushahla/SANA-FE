// Integer numerical reference models. No hardware ISA fidelity is implied.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "models.hpp"

namespace
{
constexpr int64_t voltage_min = -(1LL << 23);
constexpr int64_t voltage_max = (1LL << 23) - 1;
constexpr int64_t current_min = -(1LL << 15);
constexpr int64_t current_max = (1LL << 15) - 1;

int64_t checked_integer(const double value, const int64_t minimum,
        const int64_t maximum, const std::string &description)
{
    if (!std::isfinite(value) || std::trunc(value) != value ||
            value < static_cast<double>(minimum) ||
            value > static_cast<double>(maximum))
    {
        throw std::invalid_argument(description +
                " must be a finite integer in [" + std::to_string(minimum) +
                ", " + std::to_string(maximum) + "]");
    }
    return static_cast<int64_t>(value);
}
}

void sanafe::IntegerCurrentBasedSynapseModel::set_attribute_edge(
        const size_t address, const std::string &name, const ModelAttribute &param)
{
    if (name == "weight" || name == "w")
    {
        const auto weight = checked_integer(static_cast<double>(param),
                current_min, current_max, "Integer synapse signed 16-bit weight");
        if (weights.size() <= address)
        {
            weights.resize(address + 1);
        }
        weights.at(address) = static_cast<int16_t>(weight);
    }
}

sanafe::PipelineResult sanafe::IntegerCurrentBasedSynapseModel::update(
        const size_t address, const bool read, const long int /*timestep*/)
{
    PipelineResult result;
    result.current = read ? static_cast<double>(weights.at(address)) : 0.0;
    return result;
}

void sanafe::IntegerAccumulatorModel::set_attribute_edge(const size_t synapse_address,
        const std::string &name, const ModelAttribute &param)
{
    if (name != "delay")
    {
        return;
    }
    const auto delay = static_cast<uint8_t>(checked_integer(static_cast<double>(param), 0,
            max_delay, "Integer accumulator delay"));
    if (delay == 0U)
    {
        // Addresses beyond the table already have no delay.
        if (synapse_address < delays.size())
        {
            delays.at(synapse_address) = 0U;
        }
        return;
    }
    if (delays.size() <= synapse_address)
    {
        delays.resize(synapse_address + 1, 0U);
    }
    delays.at(synapse_address) = delay;
    holds_delayed_charges = true;
}

sanafe::PipelineResult sanafe::IntegerAccumulatorModel::update(
        const size_t address, const std::optional<double> current,
        const std::optional<size_t> synapse_address, const long int timestep)
{
    if (charges.size() <= address)
    {
        charges.resize(address + 1, std::nullopt);
        timestamps.resize(address + 1, 0L);
    }
    if (timestamps.at(address) < timestep)
    {
        charges.at(address) = 0;
        timestamps.at(address) = timestep;
    }
    if (current.has_value())
    {
        const int64_t input = checked_integer(current.value(),
                std::numeric_limits<int32_t>::min(),
                std::numeric_limits<int32_t>::max(), "Integer accumulator input");
        const size_t synapse = synapse_address.value_or(delays.size());
        const uint8_t delay = (synapse < delays.size()) ? delays[synapse] : 0U;
        if (delay > 0U)
        {
            // The charge waits for the step in which an undelayed charge would have arrived d
            // steps later, and leaves the running sum of this step as it is.
            if (pending.size() <= address)
            {
                pending.resize(address + 1);
            }
            const long int due = timestep + static_cast<long int>(delay);
            std::vector<PendingCharge> &waiting = pending.at(address);
            auto entry = std::find_if(waiting.begin(), waiting.end(),
                    [due](const PendingCharge &p) { return p.step == due; });
            if (entry == waiting.end())
            {
                waiting.push_back(PendingCharge{due, 0});
                entry = std::prev(waiting.end());
            }
            const int64_t sum = entry->charge + input;
            if (sum < std::numeric_limits<int32_t>::min() ||
                    sum > std::numeric_limits<int32_t>::max())
            {
                throw std::overflow_error(
                        "Integer accumulator delayed sum exceeds signed 32-bit range");
            }
            entry->charge = sum;
        }
        else
        {
            const int64_t sum = charges.at(address).value_or(0) + input;
            if (sum < std::numeric_limits<int32_t>::min() ||
                    sum > std::numeric_limits<int32_t>::max())
            {
                throw std::overflow_error("Integer accumulator sum exceeds signed 32-bit range");
            }
            charges.at(address) = sum;
        }
    }
    PipelineResult result;
    if (charges.at(address).has_value())
    {
        // Every signed 32-bit integer is represented exactly by double.
        result.current = static_cast<double>(charges.at(address).value());
    }
    return result;
}

std::optional<int64_t> sanafe::IntegerAccumulatorModel::release(
        const size_t address, const long int step)
{
    if (address >= pending.size())
    {
        return std::nullopt;
    }
    std::vector<PendingCharge> &waiting = pending[address];
    for (auto entry = waiting.begin(); entry != waiting.end(); ++entry)
    {
        if (entry->step == step)
        {
            const int64_t charge = entry->charge;
            *entry = waiting.back();
            waiting.pop_back();
            return charge;
        }
    }
    return std::nullopt;
}

void sanafe::IntegerAccumulatorModel::reset()
{
    charges.assign(charges.size(), std::nullopt);
    timestamps.assign(timestamps.size(), 0L);
    pending.clear();
}

void sanafe::IntegerAccumulatorModel::clear_delays()
{
    delays.clear();
    delays.shrink_to_fit();
    holds_delayed_charges = false;
}

void sanafe::Int24IfModel::set_attribute_neuron(const size_t address,
        const std::string &name, const ModelAttribute &param)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    if (name == "currents")
    {
        std::vector<int16_t> values;
        for (const auto &value : std::get<std::vector<ModelAttribute>>(param.value))
        {
            values.push_back(static_cast<int16_t>(checked_integer(
                    static_cast<double>(value), current_min, current_max,
                    "IF signed 16-bit external current")));
        }
        state.currents = std::move(values);
        state.cursor = 0;
    }
    else if (name == "threshold")
    {
        const int64_t threshold = checked_integer(static_cast<double>(param),
                1, voltage_max, "IF threshold");
        if (threshold % 2 != 0)
        {
            throw std::invalid_argument("IF threshold must be even");
        }
        state.threshold = static_cast<int32_t>(threshold);
    }
    else if (name == "initial_voltage")
    {
        state.initial = static_cast<int32_t>(checked_integer(
                static_cast<double>(param), voltage_min, voltage_max,
                "IF signed 24-bit initial voltage"));
        state.voltage = state.initial;
    }
    else if (name == "bias")
    {
        state.bias = static_cast<int16_t>(checked_integer(
                static_cast<double>(param), current_min, current_max,
                "IF signed 16-bit bias"));
    }
    else if (name == "valid_start")
    {
        state.valid_start = static_cast<int32_t>(checked_integer(
                static_cast<double>(param), 0,
                std::numeric_limits<int32_t>::max() - 1,
                "IF valid_start"));
    }
    else if (name == "valid_stop")
    {
        state.valid_stop = static_cast<int32_t>(checked_integer(
                static_cast<double>(param), 1,
                std::numeric_limits<int32_t>::max(),
                "IF valid_stop"));
    }
}

sanafe::PipelineResult sanafe::Int24IfModel::update(const size_t address,
        const std::optional<double> current, const long int /*timestep*/)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    const int64_t incoming = checked_integer(current.value_or(0.0),
            current_min, current_max, "IF signed 16-bit input current");
    if (state.valid_stop <= state.valid_start)
    {
        throw std::invalid_argument("IF valid update window requires start < stop");
    }
    // chip.sim() may be called in chunks. Its supplied timestep restarts for
    // each call, whereas the IF state persists. Track this neuron's absolute
    // update index until reset instead of using the per-call timestep.
    const size_t update_index = state.updates_seen++;
    if (update_index < static_cast<size_t>(state.valid_start) ||
            update_index >= static_cast<size_t>(state.valid_stop))
    {
        if (state.cursor < state.currents.size())
        {
            ++state.cursor;
        }
        return {std::nullopt, idle, std::nullopt, std::nullopt};
    }
    const int64_t external = state.cursor < state.currents.size()
            ? state.currents.at(state.cursor) : 0;
    // The stream and synaptic current jointly form the signed 16-bit input.
    const int64_t input = checked_integer(static_cast<double>(incoming + external),
            current_min, current_max, "IF signed 16-bit combined input current");
    const int64_t integrated = static_cast<int64_t>(state.voltage) + input + state.bias;
    state.voltage = static_cast<int32_t>(std::clamp(integrated, voltage_min, voltage_max));
    const bool spike = state.voltage >= state.threshold;
    if (spike)
    {
        state.voltage -= state.threshold;
    }
    if (state.cursor < state.currents.size())
    {
        ++state.cursor;
    }
    return {std::nullopt, spike ? fired : updated, std::nullopt, std::nullopt};
}

void sanafe::Int24IfModel::reset()
{
    for (State &state : states)
    {
        state.voltage = state.initial;
        state.cursor = 0;
        state.updates_seen = 0;
    }
}

namespace
{
// The attributes of the window path of the gated neuron, which the list of check ticks replaces,
// in the order of the bits of window_attributes_set and of the refusal that names one of them.
constexpr std::array<const char *, 5> gated_window_attributes{
        "window_start", "window_stop", "stride", "bias_at_start", "bias_per_check"};

uint8_t gated_window_attribute_bit(const std::string &name)
{
    for (size_t i = 0; i < gated_window_attributes.size(); ++i)
    {
        if (name == gated_window_attributes.at(i))
        {
            return static_cast<uint8_t>(1U << i);
        }
    }
    return 0U;
}
}

void sanafe::GatedInt24IfModel::set_attribute_neuron(const size_t address,
        const std::string &name, const ModelAttribute &param)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    const auto int32_attr = [&](const int64_t lo, const int64_t hi, const char *what) {
        return static_cast<int32_t>(checked_integer(static_cast<double>(param), lo, hi, what));
    };
    const auto integer_list = [&](const char *what) -> const std::vector<ModelAttribute> & {
        if (!std::holds_alternative<std::vector<ModelAttribute>>(param.value))
        {
            throw std::invalid_argument(std::string("IF ") + what +
                    " must be a list of integers");
        }
        return std::get<std::vector<ModelAttribute>>(param.value);
    };
    if (name == "check_ticks")
    {
        std::vector<int32_t> ticks;
        for (const auto &value : integer_list("check_ticks"))
        {
            const auto tick = static_cast<int32_t>(checked_integer(static_cast<double>(value),
                    0, std::numeric_limits<int32_t>::max(), "IF check_ticks entry"));
            if (!ticks.empty() && tick <= ticks.back())
            {
                throw std::invalid_argument("IF check_ticks must be strictly increasing, and "
                        "entry " + std::to_string(ticks.size()) + " is " +
                        std::to_string(tick) + " after " + std::to_string(ticks.back()));
            }
            ticks.push_back(tick);
        }
        state.check_ticks = std::move(ticks);
        state.has_check_ticks = true;
        state.next_check = 0;
    }
    else if (name == "check_biases")
    {
        std::vector<int32_t> biases;
        for (const auto &value : integer_list("check_biases"))
        {
            biases.push_back(static_cast<int32_t>(checked_integer(static_cast<double>(value),
                    voltage_min, voltage_max, "IF signed 24-bit check_biases entry")));
        }
        state.check_biases = std::move(biases);
        state.has_check_biases = true;
    }
    else if (name == "currents")
    {
        std::vector<int32_t> values;
        for (const auto &value : std::get<std::vector<ModelAttribute>>(param.value))
        {
            values.push_back(static_cast<int32_t>(checked_integer(
                    static_cast<double>(value), voltage_min, voltage_max,
                    "IF signed 24-bit external current")));
        }
        state.currents = std::move(values);
        state.cursor = 0;
    }
    else if (name == "graded_values")
    {
        std::vector<int32_t> values;
        for (const auto &value : std::get<std::vector<ModelAttribute>>(param.value))
        {
            values.push_back(static_cast<int32_t>(checked_integer(
                    static_cast<double>(value), std::numeric_limits<int32_t>::min(),
                    std::numeric_limits<int32_t>::max(), "IF signed 32-bit graded value")));
        }
        state.graded_values = std::move(values);
        state.graded_cursor = 0;
        state.graded_source = true;
    }
    else if (name == "hold_input")
    {
        state.hold_input = std::holds_alternative<bool>(param.value)
                ? std::get<bool>(param.value)
                : int32_attr(0, 1, "IF hold_input flag (bool or 0/1)") != 0;
    }
    else if (name == "threshold")
    {
        const int32_t threshold = int32_attr(1, voltage_max, "IF threshold");
        if (threshold % 2 != 0)
        {
            throw std::invalid_argument("IF threshold must be even");
        }
        state.threshold = threshold;
    }
    else if (name == "initial_voltage")
    {
        state.initial = int32_attr(voltage_min, voltage_max, "IF signed 24-bit initial voltage");
        state.voltage = state.initial;
    }
    else if (name == "bias_at_start")
    {
        state.bias_at_start = int32_attr(voltage_min, voltage_max, "IF signed 24-bit window bias");
    }
    else if (name == "bias_per_check")
    {
        state.bias_per_check = static_cast<int16_t>(
                int32_attr(current_min, current_max, "IF signed 16-bit bias per check"));
    }
    else if (name == "window_start")
    {
        state.window_start = int32_attr(0, std::numeric_limits<int32_t>::max() - 1, "IF window_start");
    }
    else if (name == "window_stop")
    {
        state.window_stop = int32_attr(1, std::numeric_limits<int32_t>::max(), "IF window_stop");
    }
    else if (name == "stride")
    {
        state.stride = int32_attr(1, std::numeric_limits<int32_t>::max(), "IF stride");
    }
    else if (name == "strict")
    {
        state.strict = std::holds_alternative<bool>(param.value)
                ? std::get<bool>(param.value)
                : int32_attr(0, 1, "IF strict flag (bool or 0/1)") != 0;
    }
    state.window_attributes_set |= gated_window_attribute_bit(name);
    // Checked after every attribute.
    if (state.graded_source && state.hold_input)
    {
        throw std::invalid_argument("A graded source does not take hold_input");
    }
    // The list of check ticks replaces the window and its two biases, so it is refused beside
    // any of them set explicitly, whichever of the two is set second. It is refused beside
    // hold_input, whose register is bounded by window_stop.
    if (state.has_check_ticks && (state.window_attributes_set != 0U))
    {
        for (size_t i = 0; i < gated_window_attributes.size(); ++i)
        {
            if ((state.window_attributes_set & (1U << i)) != 0U)
            {
                throw std::invalid_argument(std::string("IF check_ticks does not take ") +
                        gated_window_attributes.at(i) +
                        ", since the list of check ticks replaces the window and its biases");
            }
        }
    }
    if (state.has_check_ticks && state.hold_input)
    {
        throw std::invalid_argument("IF check_ticks does not take hold_input");
    }
}

namespace
{
std::string strict_message(const char *quantity, const int64_t value)
{
    return std::string("strict mode: ") + quantity + " " + std::to_string(value) +
            " leaves the signed 24-bit range";
}
}

sanafe::PipelineResult sanafe::GatedInt24IfModel::update(const size_t address,
        const std::optional<double> current, const long int /*timestep*/)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    if (state.graded_source)
    {
        // A graded source sends one value per update and integrates nothing. It ignores the
        // threshold, the window, both biases and the external currents, and its voltage stays
        // at its initial value.
        if (current.has_value() && current.value() != 0.0)
        {
            throw std::invalid_argument("A graded source takes no synaptic input");
        }
        const int32_t value = state.graded_cursor < state.graded_values.size()
                ? state.graded_values.at(state.graded_cursor) : 0;
        if (state.graded_cursor < state.graded_values.size())
        {
            ++state.graded_cursor;
        }
        if (value == 0)
        {
            return {std::nullopt, updated, std::nullopt, std::nullopt};
        }
        return {static_cast<double>(value), fired, std::nullopt, std::nullopt};
    }
    if (state.window_stop <= state.window_start)
    {
        throw std::invalid_argument("IF window requires window_start < window_stop");
    }
    // The two lists may reach the soma in separate calls, so their lengths are compared here,
    // from the first update on.
    if (state.has_check_ticks || state.has_check_biases)
    {
        if (!state.has_check_ticks)
        {
            throw std::invalid_argument("IF check_biases requires check_ticks");
        }
        if (state.check_ticks.size() != state.check_biases.size())
        {
            throw std::invalid_argument("IF check_ticks has " +
                    std::to_string(state.check_ticks.size()) +
                    " entries and check_biases has " +
                    std::to_string(state.check_biases.size()) +
                    ", and each check tick takes one bias");
        }
    }
    const int64_t external = state.cursor < state.currents.size()
            ? state.currents.at(state.cursor) : 0;
    if (state.cursor < state.currents.size())
    {
        ++state.cursor;
    }
    // Synaptic and external current together form one signed 24-bit input per update.
    int64_t input = 0;
    if (state.strict)
    {
        // Formed in 64 bits from a synaptic input of at most signed 32 bits, the most the
        // integer accumulator passes on, so the sum is exact. Checked before it is used.
        const int64_t synaptic = checked_integer(current.value_or(0.0),
                std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max(),
                "IF signed 32-bit synaptic input");
        input = synaptic + external;
        if (input < voltage_min || input > voltage_max)
        {
            throw sanafe::StrictRangeError(strict_message("input", input));
        }
    }
    else
    {
        input = checked_integer(current.value_or(0.0) + static_cast<double>(external),
                voltage_min, voltage_max, "IF signed 24-bit input current");
    }
    const auto u = static_cast<int64_t>(state.updates_seen++);
    // The current that drives the membrane at this update. With hold_input and before
    // window_stop it is the register, to which the input is first added.
    int64_t drive = input;
    if (state.hold_input && u < state.window_stop)
    {
        const int64_t held = static_cast<int64_t>(state.held_current) + input;
        if (state.strict && (held < voltage_min || held > voltage_max))
        {
            throw sanafe::StrictRangeError(strict_message("held current", held));
        }
        state.held_current = static_cast<int32_t>(std::clamp(held, voltage_min, voltage_max));
        drive = state.held_current;
    }
    int64_t v = static_cast<int64_t>(state.voltage) + drive;
    bool check = false;
    if (state.has_check_ticks)
    {
        // The list is read by the neuron's own update index, as the window is. Listed updates
        // already passed are skipped, which matters only when the list is set again mid-run.
        while (state.next_check < state.check_ticks.size() &&
                static_cast<int64_t>(state.check_ticks.at(state.next_check)) < u)
        {
            ++state.next_check;
        }
        check = state.next_check < state.check_ticks.size() &&
                static_cast<int64_t>(state.check_ticks.at(state.next_check)) == u;
        if (check)
        {
            v += state.check_biases.at(state.next_check);
            ++state.next_check;
        }
    }
    else
    {
        if (u == state.window_start)
        {
            v += state.bias_at_start;
        }
        check = u >= state.window_start && u < state.window_stop &&
                (u - state.window_start) % state.stride == 0;
        if (check)
        {
            v += state.bias_per_check;
        }
    }
    if (state.strict)
    {
        // The membrane is checked before the clamp and the threshold subtraction. Both
        // extremes are recorded only once both checks pass, so a stopping value is never
        // recorded.
        if (v < voltage_min || v > voltage_max)
        {
            throw sanafe::StrictRangeError(strict_message("membrane", v));
        }
        const auto in = static_cast<int32_t>(input);
        const auto mem = static_cast<int32_t>(v);
        if (!state.extremes_recorded)
        {
            state.input_min = state.input_max = in;
            state.membrane_min = state.membrane_max = mem;
            state.extremes_recorded = true;
        }
        else
        {
            state.input_min = std::min(state.input_min, in);
            state.input_max = std::max(state.input_max, in);
            state.membrane_min = std::min(state.membrane_min, mem);
            state.membrane_max = std::max(state.membrane_max, mem);
        }
    }
    state.voltage = static_cast<int32_t>(std::clamp(v, voltage_min, voltage_max));
    const bool spike = check && state.voltage >= state.threshold;
    if (spike)
    {
        state.voltage -= state.threshold;
    }
    return {std::nullopt, spike ? fired : updated, std::nullopt, std::nullopt};
}

void sanafe::GatedInt24IfModel::reset()
{
    for (State &state : states)
    {
        state.voltage = state.initial;
        state.cursor = 0;
        state.updates_seen = 0;
        state.graded_cursor = 0;
        state.extremes_recorded = false;
        state.input_min = 0;
        state.input_max = 0;
        state.membrane_min = 0;
        state.membrane_max = 0;
        state.held_current = 0;
        state.next_check = 0;
    }
}

std::map<std::string, double> sanafe::GatedInt24IfModel::get_neuron_traces(
        const size_t address)
{
    if (address >= states.size())
    {
        return {};
    }
    const State &state = states.at(address);
    std::map<std::string, double> traces;
    if (state.graded_source)
    {
        return traces;
    }
    if (state.strict)
    {
        traces = {{"input_min", static_cast<double>(state.input_min)},
                {"input_max", static_cast<double>(state.input_max)},
                {"voltage_min", static_cast<double>(state.membrane_min)},
                {"voltage_max", static_cast<double>(state.membrane_max)}};
    }
    if (state.hold_input)
    {
        traces["held_current"] = static_cast<double>(state.held_current);
    }
    return traces;
}

namespace
{
// Lava's fixed-point LIF registers: 24-bit u and v, 12-bit decays, 6-bit alignment.
constexpr int64_t lif_uv_bound = 1LL << 23;
constexpr int64_t lif_decay_unity = 1LL << 12;
constexpr int64_t lif_alignment = 1LL << 6;
// Largest activation magnitude, 2^18 + 32, for which Lava's single wrap by 2^24 keeps the
// current in (-2^23, 2^23] from every reachable current and decay (the decay keeps at most
// 4095/4096 of the current). Lava shifts any signed 32-bit activation without a check. Beyond
// this bound its current leaves 24 bits and can later overflow its 32-bit arithmetic.
constexpr int64_t lif_activation_bound = (1LL << 18) + 32;

// sign(p) * (|p| >> 12) on a 64-bit product, as in AbstractPyLifModelFixed.subthr_dynamics.
int64_t lif_decay(const int64_t value, const int64_t keep)
{
    const int64_t product = value * keep;
    return product >= 0 ? product / lif_decay_unity : -((-product) / lif_decay_unity);
}
}

void sanafe::CubaLifInt24Model::set_attribute_neuron(const size_t address,
        const std::string &name, const ModelAttribute &param)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    const auto int32_attr = [&](const int64_t lo, const int64_t hi, const char *what) {
        return static_cast<int32_t>(checked_integer(static_cast<double>(param), lo, hi, what));
    };
    if (name == "currents")
    {
        std::vector<int32_t> values;
        for (const auto &value : std::get<std::vector<ModelAttribute>>(param.value))
        {
            values.push_back(static_cast<int32_t>(checked_integer(
                    static_cast<double>(value), -lif_activation_bound, lif_activation_bound,
                    "LIF external activation")));
        }
        state.currents = std::move(values);
        state.cursor = 0;
    }
    else if (name == "du")
    {
        state.du = int32_attr(0, lif_decay_unity - 1, "LIF unsigned 12-bit du");
    }
    else if (name == "dv")
    {
        state.dv = int32_attr(0, lif_decay_unity - 1, "LIF unsigned 12-bit dv");
    }
    else if (name == "vth")
    {
        state.vth = int32_attr(0, (1LL << 17) - 1, "LIF unsigned 17-bit vth");
    }
    else if (name == "bias_mant")
    {
        state.bias_mant = int32_attr(-(1LL << 12), (1LL << 12) - 1, "LIF signed 13-bit bias_mant");
    }
    else if (name == "bias_exp")
    {
        state.bias_exp = int32_attr(0, 7, "LIF unsigned 3-bit bias_exp");
    }
    else if (name == "reset_interval")
    {
        state.reset_interval = int32_attr(0, std::numeric_limits<int32_t>::max(), "LIF reset_interval");
    }
    else if (name == "reset_offset")
    {
        state.reset_offset = int32_attr(0, std::numeric_limits<int32_t>::max(), "LIF reset_offset");
    }
    else if (name == "initial_v")
    {
        state.initial_v = int32_attr(voltage_min, voltage_max, "LIF signed 24-bit initial_v");
        state.v = state.initial_v;
    }
}

sanafe::PipelineResult sanafe::CubaLifInt24Model::update(const size_t address,
        const std::optional<double> current, const long int /*timestep*/)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    const int64_t external = state.cursor < state.currents.size()
            ? state.currents.at(state.cursor) : 0;
    if (state.cursor < state.currents.size())
    {
        ++state.cursor;
    }
    // Synaptic input and external activation together form Lava's a_in.
    const int64_t activation = checked_integer(current.value_or(0.0) + static_cast<double>(external),
            -lif_activation_bound, lif_activation_bound, "LIF input activation");
    // Lava's time_step is one-based and persists across chunked runs until reset().
    const auto t = static_cast<int64_t>(++state.updates_seen);
    if (state.reset_interval > 0 &&
            t % state.reset_interval == state.reset_offset % state.reset_interval)
    {
        state.u = 0;
        state.v = 0;
    }
    // Current: decay by (du + 1) / 4096, add the aligned input, wrap into 24 bits.
    const int64_t x = lif_decay(state.u, lif_decay_unity - (state.du + 1)) +
            activation * lif_alignment;
    const int64_t w = x > lif_uv_bound ? x - 2 * lif_uv_bound : x;
    state.u = static_cast<int32_t>(w <= -lif_uv_bound ? x + 2 * lif_uv_bound : w);
    // Voltage: decay by dv / 4096, add current and bias, clip to the symmetric 24-bit range.
    const int64_t bias = static_cast<int64_t>(state.bias_mant) * (1LL << state.bias_exp);
    const int64_t v = lif_decay(state.v, lif_decay_unity - state.dv) + state.u + bias;
    state.v = static_cast<int32_t>(std::clamp(v, -lif_uv_bound + 1, lif_uv_bound - 1));
    const bool spike = state.v > static_cast<int64_t>(state.vth) * lif_alignment;
    if (spike)
    {
        state.v = 0;
    }
    return {std::nullopt, spike ? fired : updated, std::nullopt, std::nullopt};
}

void sanafe::CubaLifInt24Model::reset()
{
    for (State &state : states)
    {
        state.u = 0;
        state.v = state.initial_v;
        state.cursor = 0;
        state.updates_seen = 0;
    }
}

namespace
{
constexpr int64_t int32_min = std::numeric_limits<int32_t>::min();
constexpr int64_t int32_max = std::numeric_limits<int32_t>::max();

// Returns the value of a sigma-delta state or intermediate, or stops where Lava's int32
// arithmetic would wrap.
int64_t checked_state(const char *name, const int64_t value)
{
    if (value < int32_min || value > int32_max)
    {
        throw sanafe::SigmaDeltaRangeError(std::string("sigma-delta state ") + name + " " +
                std::to_string(value) + " leaves signed 32 bits");
    }
    return value;
}

int64_t magnitude(const int64_t value)
{
    return value < 0 ? -value : value;
}

// value / divisor rounded toward negative infinity, as np.right_shift rounds, for a positive
// divisor. No negative operand is shifted, since C++17 leaves that implementation-defined.
int64_t floor_divide(const int64_t value, const int64_t divisor)
{
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}
}

void sanafe::SigmaDeltaInt32Model::set_attribute_neuron(const size_t address,
        const std::string &name, const ModelAttribute &param)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    const auto integer_attr = [&](const int64_t lo, const int64_t hi, const char *what) {
        return checked_integer(static_cast<double>(param), lo, hi, what);
    };
    if (name == "vth")
    {
        state.vth = integer_attr(0, int32_max, "Sigma-delta vth");
        state.vth_set = true;
    }
    else if (name == "bias")
    {
        state.bias = integer_attr(int32_min, int32_max, "Sigma-delta signed 32-bit bias");
    }
    else if (name == "state_exp")
    {
        state.state_exp = integer_attr(0, 30, "Sigma-delta state_exp");
    }
    else if (name == "corrected")
    {
        state.corrected = std::holds_alternative<bool>(param.value)
                ? std::get<bool>(param.value)
                : integer_attr(0, 1, "Sigma-delta corrected flag (bool or 0/1)") != 0;
    }
    else if (name == "currents")
    {
        std::vector<int32_t> values;
        for (const auto &value : std::get<std::vector<ModelAttribute>>(param.value))
        {
            values.push_back(static_cast<int32_t>(checked_integer(static_cast<double>(value),
                    int32_min, int32_max, "Sigma-delta signed 32-bit external input")));
        }
        state.currents = std::move(values);
        state.cursor = 0;
    }
}

sanafe::PipelineResult sanafe::SigmaDeltaInt32Model::update(const size_t address,
        const std::optional<double> current, const long int /*timestep*/)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    if (!state.vth_set)
    {
        throw sanafe::SigmaDeltaNeuronError("A sigma-delta neuron requires vth");
    }
    const int64_t synaptic = checked_integer(current.value_or(0.0), int32_min, int32_max,
            "Sigma-delta signed 32-bit synaptic input");
    const int64_t external = state.cursor < state.currents.size()
            ? state.currents.at(state.cursor) : 0;
    if (state.cursor < state.currents.size())
    {
        ++state.cursor;
    }
    // The rules of PySigmaDeltaModelFixed.run_spk and PySigmaDeltaModelFixedCorrected.run_spk,
    // in this order, in 64 bits. Every state is committed only after every check has passed.
    const int64_t input = checked_state("input", synaptic + external);
    const int64_t sigma = checked_state("sigma", state.sigma + input);
    const int64_t act_new = std::max<int64_t>(checked_state("activation", sigma + state.bias), 0);
    const int64_t divisor = int64_t{1} << state.state_exp;
    int64_t act = act_new;
    int64_t residue = state.residue;
    int64_t sent = 0;
    if (state.corrected)
    {
        const int64_t delta = checked_state("delta", act_new - state.act);
        const int64_t scaled = magnitude(delta) >= state.vth ? delta : 0;
        sent = floor_divide(scaled, divisor);
        // The residue is left as it is.
        act = checked_state("act", state.act + sent * divisor);
    }
    else
    {
        const int64_t delta = checked_state("delta", act_new - state.act + state.residue);
        const int64_t scaled = magnitude(delta) >= state.vth ? delta : 0;
        residue = delta - scaled;
        sent = floor_divide(scaled, divisor);
    }
    state.input = input;
    state.sigma = sigma;
    state.act = act;
    state.residue = residue;
    state.sent = sent;
    state.max_abs_input = std::max(state.max_abs_input, magnitude(input));
    state.max_abs_sigma = std::max(state.max_abs_sigma, magnitude(sigma));
    state.max_abs_act = std::max(state.max_abs_act, magnitude(act));
    state.max_abs_residue = std::max(state.max_abs_residue, magnitude(residue));
    state.max_abs_sent = std::max(state.max_abs_sent, magnitude(sent));
    if (sent == 0)
    {
        return {std::nullopt, updated, std::nullopt, std::nullopt};
    }
    return {static_cast<double>(sent), fired, std::nullopt, std::nullopt};
}

void sanafe::SigmaDeltaInt32Model::reset()
{
    for (State &state : states)
    {
        state.cursor = 0;
        state.sigma = 0;
        state.act = 0;
        state.residue = 0;
        state.sent = 0;
        state.input = 0;
        state.max_abs_sigma = 0;
        state.max_abs_act = 0;
        state.max_abs_residue = 0;
        state.max_abs_sent = 0;
        state.max_abs_input = 0;
    }
}

double sanafe::SigmaDeltaInt32Model::get_potential(const size_t address)
{
    return address < states.size() ? static_cast<double>(states.at(address).sigma) : 0.0;
}

std::map<std::string, double> sanafe::SigmaDeltaInt32Model::get_neuron_traces(
        const size_t address)
{
    static const State empty{};
    const State &state = address < states.size() ? states.at(address) : empty;
    // Every value is within 2^31 in magnitude, so a double holds it exactly.
    return {{"sigma", static_cast<double>(state.sigma)},
            {"act", static_cast<double>(state.act)},
            {"residue", static_cast<double>(state.residue)},
            {"sent", static_cast<double>(state.sent)},
            {"input", static_cast<double>(state.input)},
            {"max_abs_sigma", static_cast<double>(state.max_abs_sigma)},
            {"max_abs_act", static_cast<double>(state.max_abs_act)},
            {"max_abs_residue", static_cast<double>(state.max_abs_residue)},
            {"max_abs_sent", static_cast<double>(state.max_abs_sent)},
            {"max_abs_input", static_cast<double>(state.max_abs_input)}};
}

sanafe::PipelineResult sanafe::SigmaInt32Model::update(const size_t address,
        const std::optional<double> current, const long int /*timestep*/)
{
    if (states.size() <= address)
    {
        states.resize(address + 1);
    }
    State &state = states.at(address);
    // The rule of PySigmaModelFixed adds a_in to sigma, then sends sigma.
    const int64_t input = checked_integer(current.value_or(0.0), int32_min, int32_max,
            "Sigma signed 32-bit synaptic input");
    const int64_t sigma = checked_state("sigma", state.sigma + input);
    state.input = input;
    state.sigma = sigma;
    state.sent = sigma;
    state.max_abs_input = std::max(state.max_abs_input, magnitude(input));
    state.max_abs_sigma = std::max(state.max_abs_sigma, magnitude(sigma));
    state.max_abs_sent = std::max(state.max_abs_sent, magnitude(sigma));
    if (sigma == 0)
    {
        return {std::nullopt, updated, std::nullopt, std::nullopt};
    }
    return {static_cast<double>(sigma), fired, std::nullopt, std::nullopt};
}

void sanafe::SigmaInt32Model::reset()
{
    states.assign(states.size(), State{});
}

double sanafe::SigmaInt32Model::get_potential(const size_t address)
{
    return address < states.size() ? static_cast<double>(states.at(address).sigma) : 0.0;
}

std::map<std::string, double> sanafe::SigmaInt32Model::get_neuron_traces(const size_t address)
{
    static const State empty{};
    const State &state = address < states.size() ? states.at(address) : empty;
    return {{"sigma", static_cast<double>(state.sigma)},
            {"sent", static_cast<double>(state.sent)},
            {"input", static_cast<double>(state.input)},
            {"max_abs_sigma", static_cast<double>(state.max_abs_sigma)},
            {"max_abs_sent", static_cast<double>(state.max_abs_sent)},
            {"max_abs_input", static_cast<double>(state.max_abs_input)}};
}
