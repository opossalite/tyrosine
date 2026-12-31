# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

# Evolve a network that computes XOR, using tyrosine-server from Elixir.
#
#     mix run xor.exs                        use the server on the default socket
#     mix run xor.exs --socket PATH          use the server on another socket
#     mix run xor.exs --server BINARY        start a private, temporary server (no setup)
#
# Other options: --seed N (1), --generations N (300), and --temporary to not keep the
# lineage on the server's disk. The exit status is 0 if XOR was solved, 1 if not.

defmodule Xor do
  @cases [{[0.0, 0.0], 0.0}, {[0.0, 1.0], 1.0}, {[1.0, 0.0], 1.0}, {[1.0, 1.0], 0.0}]
  @inputs Enum.map(@cases, &elem(&1, 0))
  @targets Enum.map(@cases, &elem(&1, 1))

  @switches [
    socket: :string,
    server: :string,
    seed: :integer,
    generations: :integer,
    temporary: :boolean
  ]

  def main(args) do
    {options, _} = OptionParser.parse!(args, strict: @switches)

    if options[:server] do
      TyrosineClient.with_server(options[:server], &run(&1, options))
    else
      run(options[:socket] || TyrosineClient.default_socket(), options)
    end
  end

  defp run(socket_path, options) do
    client = TyrosineClient.connect(socket_path)
    solved = client |> create(options) |> evolve(options[:generations] || 300)
    TyrosineClient.close(client)
    solved
  end

  defp create(client, options) do
    settings = [
      population_size: 150,
      seed: options[:seed] || 1,
      # Any setting left out keeps its default.
      species_compatibility_threshold: 3.0
    ]

    server = "on tyrosine-server #{client.server_version}"

    if options[:temporary] do
      IO.puts("temporary lineage #{server}")
      TyrosineClient.temporary_lineage(client, "xor", 2, 1, settings)
    else
      # Lineages live in projects; the server creates this one with its first lineage.
      # Running this again with the same seed continues its lineage.
      id = "seed-#{settings[:seed]}"

      lineage =
        if TyrosineClient.lineage_exists?(client, "xor-example", id) do
          TyrosineClient.open_lineage(client, "xor-example", id)
        else
          TyrosineClient.create_lineage(client, "xor-example", id, 2, 1, settings)
        end

      IO.puts("lineage #{lineage.id} in project #{lineage.project} #{server}")
      lineage
    end
  end

  # Try every network on the four cases, score them, breed the next generation, and repeat
  # until the best network is right on every case.
  defp evolve(lineage, max_generations) do
    solution =
      Enum.find_value(1..max_generations//1, fn _ ->
        summary = TyrosineClient.evolve_with(lineage, @inputs, &score/1)
        report_progress(summary)
        if solved?(summary["best_outputs"]), do: summary
      end)

    if solution do
      report_solution(lineage, solution)
    else
      IO.puts("XOR was not solved within #{max_generations} generations")
    end

    solution != nil
  end

  # One network's fitness. `outputs` holds its output list for each case.
  defp score(outputs) do
    errors = Enum.zip_with(outputs, @targets, fn [output], target -> abs(output - target) end)
    closeness = max(0.0, 4.0 - Enum.sum(errors))
    closeness * closeness
  end

  defp solved?(outputs) do
    outputs
    |> Enum.zip(@targets)
    |> Enum.all?(fn {[output], target} -> output > 0.5 == target > 0.5 end)
  end

  defp report_progress(%{"generation" => generation} = summary)
       when rem(generation, 10) == 0 do
    fitness = :erlang.float_to_binary(summary["best_fitness"], decimals: 3)
    species = summary["num_species"]
    IO.puts("generation #{generation}: best fitness #{fitness}, #{species} species")
  end

  defp report_progress(_), do: :ok

  defp report_solution(lineage, %{"generation" => generation} = summary) do
    genome = TyrosineClient.genome(lineage, generation, summary["best_position"])
    enabled = Enum.count(genome["connections"], & &1["enabled"])
    ancestors = map_size(TyrosineClient.ancestry(lineage, summary["best_id"])["ancestors"])

    IO.puts(
      "XOR solved in generation #{generation} by individual #{summary["best_id"]} " <>
        "(#{enabled} connections, #{ancestors} ancestors)"
    )
  end
end

unless Xor.main(System.argv()), do: exit({:shutdown, 1})
