# Before the workshop: run your first SimOpt experiment

Use the computer you’ll bring to the workshop. You’ll need an internet connection and a web browser. By the end, you’ll have a plot showing how the ADAM solver did on a simulated inventory problem.

## 1. Install uv

uv will install Python and SimOpt for you. Start with the instructions for your computer. For each command, copy the line into the indicated window, press **Enter** (or **Return**), and wait for the prompt to come back before continuing.

**Windows.** Open the Start menu, type **PowerShell**, and open **Windows PowerShell**. Run this command. Accept the installation prompt if one appears.

```powershell
winget install --id=astral-sh.uv -e
```

**Mac.** Press **Command + Space**, type **Terminal**, and press **Return**. **Linux.** Open **Terminal** from your applications menu. On either system, run this command.

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Close the PowerShell or Terminal window and open a new one the same way. Check that uv is ready by running the command below. You should see `uv` followed by a version number. If your computer doesn’t recognize the installer command, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```text
uv --version
```

## 2. Install Python

In the new window, run the following command. SimOpt uses Python 3.13 for this workshop. A message saying it is already installed also means you can continue.

```text
uv python install 3.13
```

## 3. Start SimOpt Web

SimOpt Web saves your experiment results in a **results** folder inside the folder your window is working in. Make a folder for the workshop and move into it so your results are easy to find later.

**Windows (PowerShell).** Run these two commands.

```powershell
New-Item -ItemType Directory -Force "$HOME\simopt-workshop"
Set-Location "$HOME\simopt-workshop"
```

**Mac or Linux (Terminal).** Run these two commands.

```sh
mkdir -p ~/simopt-workshop
cd ~/simopt-workshop
```

Your results will be saved in the **simopt-workshop** folder inside your home folder.

You’ll use a notebook on workshop day. Open the [workshop notebook on GitHub](https://github.com/simopt-admin/simopt/blob/master/workshop/wsc26-notebook.ipynb) in your browser and click the **Download raw file** button. Move the downloaded **wsc26-notebook.ipynb** into the **simopt-workshop** folder.

In the same PowerShell or Terminal window, run the command below. It downloads SimOpt and starts SimOpt Web. The first launch may take a few minutes while uv downloads the software.

```text
uv tool run --python 3.13 --refresh-package simoptlib --from "simoptlib==1.3.0.*" simopt web --no-reload
```

When you see **Application startup complete**, leave that window open. Open your browser and visit [SimOpt Web on your computer](http://127.0.0.1:8000). If the browser says it can’t connect, check that the terminal is still open and shows the startup message, then refresh the page.

To stop SimOpt after the exercise, click the terminal window and press **Ctrl + C** (also on Mac). To start it again on workshop day, open a new window, move into the workshop folder again (the second of the two commands above, `Set-Location` or `cd`), repeat the SimOpt command, and reopen the browser link.

## 4. Run CNTNEWS-1 with ADAM

Imagine you have to choose how much stock to order before you know how much customers will buy. **CNTNEWS-1** simulates the profit from an order. **ADAM** uses those simulations to search for an order quantity with higher expected profit.

1. In SimOpt Web, open **Simulation Optimization**. On the **Solvers** tab, choose **ADAM** and click **+ Add Solver**.
2. Open **Problems** and choose the entry beginning with **CNTNEWS-1**. Leave the numbers as they are and click **+ Add Problem**. Check that both ADAM and CNTNEWS-1 appear in the experiment panel.
3. Open **Plots**, select **ALL** from the plot types, and click **+ Add Plot**. This asks for a progress curve for each run of ADAM.
4. Leave the remaining settings at their defaults and click **Run Experiment**. The results open in a new browser tab. If your browser blocks it, allow pop-ups for this local page.
5. Watch the results log for **completed successfully**, then find the progress plot on the results page. Read a curve from left to right to follow one run as ADAM spends more of its simulation budget. With the default settings, a lower value means the recommended order quantity is closer in expected profit to the reference solution.

Once you can see the completed run and its plot, you’re ready for the workshop.
