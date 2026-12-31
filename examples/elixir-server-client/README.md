# Tyrosine from Elixir, through the server

Evolves a network that computes XOR from Elixir, with `tyrosine-server` doing the
evolution.

- [`lib/tyrosine_client.ex`](lib/tyrosine_client.ex): a small client, the module
  `TyrosineClient`. Copy it into your own project. Its only dependency is
  [`msgpax`](https://hex.pm/packages/msgpax).
- [`xor.exs`](xor.exs): the XOR program that uses it.

It works on Linux and macOS. It does not work on Windows, where the server listens on a
named pipe, which Erlang cannot connect to.

## Run it

1. Install Elixir 1.14 or newer, which brings Erlang with it:

   | System | Command |
   |---|---|
   | Arch Linux | `sudo pacman -S elixir` |
   | Fedora | `sudo dnf install elixir` |
   | macOS (Homebrew) | `brew install elixir` |
   | anything else | see [elixir-lang.org/install](https://elixir-lang.org/install.html) |

   Check it with `elixir --version`.
2. Install the server (needs Rust from [rustup.rs](https://rustup.rs)):
   `cargo install tyrosine-server`
3. In this folder, fetch the dependency:

   ```sh
   mix local.hex     # once: installs Hex, Elixir's package manager
   mix deps.get
   ```

4. Either start a server and connect to it:

   ```sh
   tyrosine-server &
   mix run xor.exs
   ```

   or let the example start a private, temporary server by itself:

   ```sh
   mix run xor.exs --server tyrosine-server
   ```

   To use the server from this repository instead of installing it, run
   `cargo build --release -p tyrosine-server` in the repository's root folder, then
   `mix run xor.exs --server ../../target/release/tyrosine-server` here.

It ends with:

```text
XOR solved in generation 22 by individual 3244 (8 connections, 85 ancestors)
```

| Option | Meaning |
|---|---|
| `--socket <path>` | Use the server on another socket. |
| `--server <program>` | Start this server privately, and delete its lineages afterwards. |
| `--seed <n>` | The seed (default 1). |
| `--generations <n>` | Give up after this many generations (default 300). |
| `--temporary` | Do not keep the lineage on the server's disk. |

Running it again with the same `--seed` continues its lineage. Lineages are saved in the server's project `xor-example`, created the first time: the
folder `projects/xor-example/` in the server's root (by default your system's
application-data folder; see the guide). The [user guide](../../docs/USER_GUIDE.md)
covers the server, where lineages are kept, and the protocol.

## Use it in your own project

Copy `lib/tyrosine_client.ex` into your project's `lib/`, and add the dependency to
`mix.exs`:

```elixir
defp deps do
  [{:msgpax, "~> 2.4"}]
end
```
