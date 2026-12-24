# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

defmodule TyrosineExample.MixProject do
  use Mix.Project

  def project do
    [
      app: :tyrosine_example,
      version: "0.1.0",
      elixir: "~> 1.14",
      deps: [{:msgpax, "~> 2.4"}]
    ]
  end

  def application, do: [extra_applications: [:logger]]
end
