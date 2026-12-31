# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

defmodule TyrosineClient do
  @moduledoc """
  A small client for tyrosine-server. Copy this file into your project.

  Its only dependency is `msgpax`. It works on Linux and macOS: Erlang cannot connect to
  the named pipe that the server uses on Windows.

      client = TyrosineClient.connect()
      lineage = TyrosineClient.create_lineage(client, "my-project", "xor", 2, 1, seed: 1)
      summary = TyrosineClient.evolve_with(lineage, inputs, score)

      history = TyrosineClient.inspect_lineage(client, "my-project", "xor")   # read-only
      best = history |> TyrosineClient.generation(0) |> TyrosineClient.best()
      TyrosineClient.genome(history, 0, best["position"])

  Lineages are kept in projects, which are named folders on the server. What the server
  sends (summaries, generations, genomes) is returned as maps with string keys; the field
  names are listed in docs/USER_GUIDE.md, section 5.4.

  A connection has at most one open lineage. Opening, creating or forking a lineage closes
  the previous one, whose struct then stops working.

  Every function raises `TyrosineClient.Error` if the request fails.
  """

  use GenServer

  defmodule Error do
    @moduledoc """
    A request failed. `code` is stable: match on it, not on the message.

    `layer` is "Protocol" (the request was out of place), "Application" (Tyrosine itself
    refused it), "Transport" (the connection failed) or "Client" (this module refused it).
    """
    defexception [:layer, :code, :message]
  end

  defmodule Lineage do
    @moduledoc """
    A lineage. `open` identifies the time it was opened in this connection; it is `nil`
    for a saved lineage that is only read. `project` is `nil` for a temporary lineage.
    """
    @enforce_keys [:client, :project, :id, :open, :config]
    defstruct @enforce_keys
  end

  defstruct [:pid, :server_version]

  @protocol_version 5

  # --- Connecting ---

  @doc "Where the server listens unless told otherwise (the same rule as the server)."
  def default_socket do
    directory =
      case System.get_env("XDG_RUNTIME_DIR") do
        unset when unset in [nil, ""] -> System.tmp_dir!()
        directory -> directory
      end

    Path.join(directory, "tyrosine.sock")
  end

  @doc """
  Connect to a running server. The connection is a process linked to the caller, so it
  closes if the caller crashes. Several processes may use it; their requests take turns.
  """
  def connect(socket_path \\ default_socket()) do
    # `packet: 4` is exactly the protocol's framing: a 4-byte big-endian length before
    # each message, added and removed by Erlang.
    options = [:binary, packet: 4, active: false]

    socket =
      case :gen_tcp.connect({:local, socket_path}, 0, options) do
        {:ok, socket} -> socket
        {:error, reason} -> raise transport_error(reason, "cannot connect to #{socket_path}")
      end

    hello = %{"protocol_version" => @protocol_version, "client_name" => "elixir"}

    case exchange(socket, %{"Hello" => hello}) do
      {:ok, %{"Welcome" => welcome}} ->
        {:ok, pid} = GenServer.start_link(__MODULE__, socket)
        :ok = :gen_tcp.controlling_process(socket, pid)
        %__MODULE__{pid: pid, server_version: welcome["server_version"]}

      {:ok, %{"Response" => %{"result" => %{"Err" => error}}}} ->
        :gen_tcp.close(socket)
        raise server_error(error)

      {:error, error} ->
        raise error
    end
  end

  @doc """
  Close the connection. The open lineage is closed with it, and temporary lineages are
  deleted.
  """
  def close(%__MODULE__{pid: pid}), do: GenServer.stop(pid)

  # --- Projects and lineages ---

  @doc "The names of all projects, sorted."
  def projects(client), do: request(client, "ListProjects")["Projects"]

  @doc "A summary of every lineage of a project. Fails with `project_not_found` if missing."
  def lineages(client, project) do
    request(client, %{"ListLineages" => %{"project" => project}})["Lineages"]
  end

  @doc "Whether the project has a lineage with this ID. `false` if there is no project."
  def lineage_exists?(client, project, id) do
    request(client, %{"LineageExists" => %{"project" => project, "lineage" => id}})["Exists"]
  end

  @doc """
  Create a lineage and open it. You choose its ID: 1 to 64 letters, digits, `-` or `_`. Fails
  with `lineage_exists` if there is one with this ID already. The project is created with its
  first lineage.

  `settings` are any others by name, such as `population_size: 300, seed: 7`. Anything
  missing keeps its default.
  """
  def create_lineage(client, project, id, num_inputs, num_outputs, settings \\ []) do
    config = config(num_inputs, num_outputs, settings)
    op = %{"CreateLineage" => %{"project" => project, "lineage" => id, "config" => config}}
    {"Done", open} = send_op(client, op, nil, :opens)
    opened(client, project, id, open)
  end

  @doc "Like `create_lineage/6`, but the lineage is deleted when the connection closes."
  def temporary_lineage(client, id, num_inputs, num_outputs, settings \\ []) do
    config = config(num_inputs, num_outputs, settings)
    op = %{"CreateTemporaryLineage" => %{"lineage" => id, "config" => config}}
    {"Done", open} = send_op(client, op, nil, :opens)
    opened(client, nil, id, open)
  end

  @doc """
  Open a saved lineage to continue it. Fails with `lineage_busy` if another connection has
  it open.
  """
  def open_lineage(client, project, id) do
    op = %{"OpenLineage" => %{"project" => project, "lineage" => id}}
    {"Done", open} = send_op(client, op, nil, :opens)
    opened(client, project, id, open)
  end

  @doc "A saved lineage, to read and fork. Sends nothing, and never locks the lineage."
  def inspect_lineage(client, project, id) do
    %Lineage{client: client, project: project, id: id, open: nil, config: nil}
  end

  # --- Evolving the open lineage ---

  @doc "The current generation, not evaluated yet."
  def current(%Lineage{} = lineage), do: request_open(lineage, "Current")["Generation"]

  @doc """
  Activate the network at `position` of the current generation. Returns its list of
  outputs.
  """
  def activate(%Lineage{} = lineage, position, row) do
    op = %{"Activate" => %{"position" => position, "inputs" => floats(row)}}
    request_open(lineage, op)["Outputs"]["values"]
  end

  @doc """
  Activate every network of the current generation. `rows` has one input row per network,
  in position order. Returns one list of outputs per network.
  """
  def activate_all(%Lineage{} = lineage, rows) do
    op = %{"ActivateAll" => %{"inputs" => rows |> Enum.concat() |> floats()}}
    %{"rows" => count, "values" => values} = request_open(lineage, op)["Outputs"]
    Enum.chunk_every(values, div(length(values), count))
  end

  @doc """
  Save the fitness of the current generation (one value per individual, higher is better)
  and breed the next. Returns the summary of the generation that was scored.
  """
  def evolve(%Lineage{} = lineage, fitness) do
    request_open(lineage, %{"Evolve" => %{"fitness" => floats(fitness)}})["Summary"]
  end

  @doc """
  One generation the easy way, when every network is tried on the same inputs (a dataset,
  test cases).

  Every network is activated on each row of `inputs`. Then `score` is called once per
  network with its list of outputs, one per row of `inputs`, and returns its fitness.
  Returns the summary from `evolve/2`, plus `"best_outputs"`: the best network's outputs.

  It takes one server call per input row, not one per network, so it stays fast.
  """
  def evolve_with(%Lineage{} = lineage, inputs, score) when is_function(score, 1) do
    size = lineage.config["population_size"]
    per_row = for row <- inputs, do: activate_all(lineage, List.duplicate(row, size))
    per_network = Enum.zip_with(per_row, & &1)
    summary = evolve(lineage, Enum.map(per_network, score))
    Map.put(summary, "best_outputs", Enum.at(per_network, summary["best_position"]))
  end

  @doc "Close the lineage. It stays saved (unless temporary) and can be opened again."
  def close_lineage(%Lineage{} = lineage) do
    {"Done", _} = send_op(lineage.client, "CloseLineage", require_open(lineage), :closes)
    :ok
  end

  # --- Reading an open or saved lineage ---

  @doc "id, config, num_evaluated, forked_from, best_fitness and best_species."
  def info(%Lineage{} = lineage), do: read(lineage, "Info", %{})["Lineage"]

  @doc "An evaluated generation: number, summary, individuals and species."
  def generation(%Lineage{} = lineage, number) do
    read(lineage, "Generation", %{"generation" => number})["Generation"]
  end

  @doc "The genome (nodes and connections) of the individual at `position` of a generation."
  def genome(%Lineage{} = lineage, generation, position) do
    read(lineage, "Genome", %{"generation" => generation, "position" => position})["Genome"]
  end

  @doc """
  The ancestors of an individual. `"ancestors"` is a map keyed by individual ID.
  `generations_back` limits how far back it goes.
  """
  def ancestry(%Lineage{} = lineage, individual, generations_back \\ nil) do
    fields = %{"individual" => individual, "generations_back" => generations_back}
    read(lineage, "Ancestry", fields)["Ancestry"]
  end

  @doc "The IDs of an individual's descendants, in order of first appearance."
  def descendants(%Lineage{} = lineage, individual) do
    read(lineage, "Descendants", %{"individual" => individual})["Descendants"]
  end

  @doc """
  A new lineage, called `id`, whose first generations are copies of this one's, up to and including
  `generation`. It is open, and continues from `generation + 1`.

  `changes` are settings to change from there on, such as
  `add_node_rate: 0.1, species_stagnation_limit: nil`. `nil` turns one off. Inputs and
  outputs can only be added, and `seed` and `initial_connectivity` can't change.
  """
  def fork_from(%Lineage{client: client} = lineage, id, generation, changes \\ []) do
    fork = %{
      "source" => ref(lineage),
      "generation" => generation,
      "lineage" => id,
      "changes" => Map.new(changes, fn {name, value} -> {to_string(name), value} end)
    }

    op = %{"ForkLineage" => fork}
    {"Done", open} = send_op(client, op, lineage.open, :opens)
    opened(client, lineage.project, id, open)
  end

  # --- Looking at a generation ---

  @doc "The individual with the highest fitness (`nil` for the current generation)."
  def best(%{"summary" => nil}), do: nil

  def best(%{"summary" => summary, "individuals" => individuals}) do
    Enum.at(individuals, summary["best_position"])
  end

  @doc """
  Every individual, highest fitness first; on a tie, the lower position first (`nil` for
  the current generation).
  """
  def ranked(%{"summary" => nil}), do: nil

  # sort_by is stable, so equal fitness keeps position order.
  def ranked(%{"individuals" => individuals}),
    do: Enum.sort_by(individuals, & &1["fitness"], :desc)

  # --- A private server ---

  @doc """
  Start a private server, call `fun` with the path of its socket, and stop the server. Its
  lineages are kept in a temporary directory that is deleted afterwards. Handy for scripts
  and tests; for real work, run the server yourself.
  """
  def with_server(binary \\ "tyrosine-server", fun) do
    # A bare name is looked up in PATH; anything with a slash is a path.
    program = if String.contains?(binary, "/"), do: Path.expand(binary), else: binary
    executable = System.find_executable(program) || raise "cannot find the program #{binary}"
    scratch = Path.join(System.tmp_dir!(), "tyrosine-#{System.pid()}-#{unique_id()}")
    File.mkdir!(scratch)
    socket_path = Path.join(scratch, "tyrosine.sock")

    # The shell stops the server when it reads a line, or when its input closes because
    # this program ended, however it ended. So no server is ever left running.
    script = ~S"""
    scratch=$1; shift
    "$@" &
    read -r _
    kill $!
    wait
    rm -rf "$scratch"
    """

    command = [executable, "--root", Path.join(scratch, "data"), "--socket", socket_path]
    args = ["-c", script, "sh", scratch | command]
    port = Port.open({:spawn_executable, "/bin/sh"}, [:binary, :exit_status, args: args])

    try do
      wait_for_server(socket_path, 200)
      fun.(socket_path)
    after
      Port.command(port, "stop\n")

      receive do
        {^port, {:exit_status, _}} -> :ok
      end
    end
  end

  defp wait_for_server(socket_path, 0), do: raise("no server answered on #{socket_path}")

  defp wait_for_server(socket_path, attempts) do
    case :gen_tcp.connect({:local, socket_path}, 0, []) do
      {:ok, socket} ->
        :gen_tcp.close(socket)

      {:error, _} ->
        Process.sleep(50)
        wait_for_server(socket_path, attempts - 1)
    end
  end

  # --- Requests ---

  defp request(client, op), do: client |> send_op(op, nil, :keeps) |> elem(0)

  defp request_open(lineage, op) do
    lineage.client |> send_op(op, require_open(lineage), :keeps) |> elem(0)
  end

  defp read(lineage, name, fields) do
    op = %{name => Map.put(fields, "lineage", ref(lineage))}
    lineage.client |> send_op(op, lineage.open, :keeps) |> elem(0)
  end

  defp ref(%Lineage{open: nil} = lineage) do
    %{"Saved" => %{"project" => lineage.project, "lineage" => lineage.id}}
  end

  defp ref(%Lineage{}), do: "Open"

  defp require_open(%Lineage{open: nil} = lineage), do: raise(not_open_error(lineage.id))
  defp require_open(%Lineage{open: open}), do: open

  # `required` is the `open` of the lineage that must still be open (nil: none needed).
  # `effect` is what success does to the open lineage: :keeps, :opens or :closes.
  # Returns the reply, and the `open` of the lineage that is open now.
  defp send_op(%__MODULE__{pid: pid}, op, required, effect) do
    case GenServer.call(pid, {:request, op, required, effect}, :infinity) do
      {:ok, reply, open} -> {reply, open}
      {:error, error} -> raise error
    end
  end

  defp opened(client, project, id, open) do
    lineage = %Lineage{client: client, project: project, id: id, open: open, config: nil}
    %{lineage | config: info(lineage)["config"]}
  end

  defp config(num_inputs, num_outputs, settings) do
    settings
    |> Map.new(fn {name, value} -> {Atom.to_string(name), value} end)
    |> Map.merge(%{"num_inputs" => num_inputs, "num_outputs" => num_outputs})
  end

  defp floats(numbers), do: Enum.map(numbers, &(&1 * 1.0))

  # --- The connection process ---

  @impl true
  def init(socket), do: {:ok, %{socket: socket, open: nil}}

  @impl true
  def handle_call({:request, _op, required, _effect}, _from, %{open: open} = state)
      when required != nil and required != open do
    {:reply, {:error, not_open_error()}, state}
  end

  def handle_call({:request, op, _required, effect}, _from, state) do
    id = unique_id()

    case exchange(state.socket, %{"Request" => %{"id" => id, "op" => op}}) do
      {:ok, %{"Response" => %{"id" => ^id, "result" => %{"Ok" => reply}}}} ->
        open =
          case effect do
            :keeps -> state.open
            :opens -> make_ref()
            :closes -> nil
          end

        {:reply, {:ok, reply, open}, %{state | open: open}}

      {:ok, %{"Response" => %{"result" => %{"Err" => error}}}} ->
        {:reply, {:error, server_error(error)}, state}

      {:error, error} ->
        {:stop, :normal, {:error, error}, state}
    end
  end

  # Send one message and wait for the answer.
  defp exchange(socket, message) do
    with :ok <- :gen_tcp.send(socket, Msgpax.pack!(message)),
         {:ok, answer} <- :gen_tcp.recv(socket, 0) do
      {:ok, Msgpax.unpack!(answer)}
    else
      {:error, reason} -> {:error, transport_error(reason, "the connection failed")}
    end
  end

  defp unique_id, do: System.unique_integer([:positive])

  defp server_error(%{"layer" => layer, "code" => code, "message" => message}) do
    %Error{layer: layer, code: code, message: "#{layer}/#{code}: #{message}"}
  end

  defp transport_error(reason, what) do
    message = "#{what}: #{:inet.format_error(reason)}"
    %Error{layer: "Transport", code: to_string(reason), message: message}
  end

  defp not_open_error(id \\ nil) do
    message = "lineage #{id && id <> " "}is not open in this connection"
    %Error{layer: "Client", code: "lineage_not_open", message: message}
  end
end
