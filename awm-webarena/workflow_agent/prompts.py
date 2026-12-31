"""All prompts. The induction and judge texts come from the original AWM code."""

AGENT = """\
You are an agent trying to solve a web task based on the content of the page and
a user instruction. You can interact with the page and explore. Each time you
submit an action it will be sent to the browser and you will receive a new page.

# Actions
{actions}

# Rules
- The page is an accessibility tree. The text in [brackets] is an element's id: click('42') for [42].
- Use only ids that are on the current page.
- The page already contains what is below the screen: scrolling shows nothing new.
- Do not repeat an action that did not help; try another way, such as another link or goto with a URL.
- You may give several actions, one per line, only if they all use the current page (like filling a form).
- Stay on this website.
- When the task is finished, or to answer a question, call send_msg_to_user with a short, exact answer.
- If the task cannot be done on this website, call report_infeasible.

# Answer format
<reason>
What the last action did and what to do next, in one to three sentences.
</reason>
<action>
click('42')
</action>
"""

MEMORY = """
# Workflows from earlier tasks
Reuse these steps when they fit the task. Their element ids and values come from
other pages: always take ids from the current page.

{memory}
"""

STEP = """\
# Task
{goal}

# Your previous steps
{history}

# Current page
{page}

Give the next step in the required format."""

JUDGE = """\
You are an expert in evaluating the performance of a web navigation agent. The agent is designed to help a human user navigate a website to complete a task. Given the user's intent, the agent's action history, the final state of the webpage, and the agent's response to the user, your goal is to decide whether the agent's execution is successful or not.

There are three types of tasks:
1. Information seeking: The user wants to obtain certain information from the webpage, such as the information of a product, reviews, map info, comparison of map routes, etc. The bot's response must contain the information the user wants, or explicitly state that the information is not available. Otherwise, e.g. the bot encounters an exception and respond with the error content, the task is considered a failure. Besides, be careful about the sufficiency of the agent's actions. For example, when asked to list the top-searched items in a shop, the agent should order the items by the number of searches, and then return the top items. If the ordering action is missing, the task is likely to fail.
2. Site navigation: The user wants to navigate to a specific page. Carefully examine the bot's action history and the final state of the webpage to determine whether the bot successfully completes the task. No need to consider the bot's response.
3. Content modification: The user wants to modify the content of a webpage or configuration. Carefully examine the bot's action history and the final state of the webpage to determine whether the bot successfully completes the task. No need to consider the bot's response.

Answer in exactly two lines:
Thoughts: <your reasoning>
Status: success or failure
"""

JUDGE_INPUT = """\
User intent: {goal}

Action history:
{actions}

Agent's last thought:
{thought}

Final state of the webpage:
{page}

Agent's response to the user: {response}"""

INDUCE = """\
Given a list of web navigation tasks, your task is to extract the common workflows to solve these tasks.
Each given task contains a natural language instruction, and a series of actions to solve the task. You need to find the repetitive subset of actions across multiple tasks, and extract each of them out as a workflow.
Each workflow should be a commonly-reused sub-routine of the tasks. Do not generate similar or overlapping workflows. Each workflow should have at least two steps. Represent the non-fixed elements (input text, button strings) with descriptive variable names as shown in the example.
Keep the values of invariant elements, e.g., id of "Search" or "Customers", as they will share and stay invariant across tasks.
Try to generate as many workflows that can cover all the tasks in the input list.

{example}


## Concrete Examples

{runs}

## Summary Workflows
"""

INDUCE_EXAMPLE = """\
## Concrete Examples

Query: What is the date when I made my first purchase on this site?
Actions:
<reason>
To find the date of the first purchase, I need to navigate to the order history section of the user's account. I will start by clicking on the "My Account" link.
</reason>
<action>
click('227')
</action>

<reason>
To find the date of the first purchase, I need to navigate to the "My Orders" section where the order history is listed. From there, I can look for the earliest order date. I will start by clicking on the "My Orders" link in the left sidebar.
</reason>
<action>
click('1843')
</action>

<reason>
To find the date of the first purchase, I need to look at the earliest date in the "Date" column of the "Orders" table. The current page shows the first 10 orders, but there are multiple pages. I will navigate to the last page to find the earliest order date.
</reason>
<action>
click('1788')
</action>

<reason>
To find the date of the first purchase, I need to look for the earliest date in the "Date" column of the "My Orders" table. From the current view, the earliest date visible is "5/2/23". However, there might be more orders on other pages. I will navigate to the last page to ensure I find the earliest date.
</reason>
<action>
click('1784')
</action>

<reason>
To find the earliest purchase date, I need to look at the "Date" column in the "Orders" table and identify the earliest date listed. The dates currently visible are: 4/27/22, 4/5/22, 3/10/22, 3/2/22, 3/2/22. The earliest date visible is 3/2/22. I will respond with this date.
</reason>
<action>
send_msg_to_user('The earliest purchase date is 3/2/22.')
</action>

Query: I want to browse the products in the Cabinets, Racks & Shelves category

<reason>
To browse the products in the Cabinets, Racks & Shelves category, I need to navigate to the "Home & Kitchen" section, which likely contains the Cabinets, Racks & Shelves category. I will start by hovering over the "Home & Kitchen" menu item to reveal the subcategories.
</reason>
<action>
hover('735')
</action>

<reason>
To browse the products in the Cabinets, Racks & Shelves category, I need to navigate to the "Storage & Organization" section under the "Home & Kitchen" menu. I will start by hovering over the "Storage & Organization" menu item to reveal the subcategories.
</reason>
<action>
hover('786')
</action>

<reason>
To browse the products in the Cabinets, Racks & Shelves category, I need to click on the "Racks, Shelves & Drawers" link under the "Storage & Organization" menu. This will take me to the desired category.
</reason>
<action>
click('797')
</action>

<reason>
The current page is displaying the "Racks, Shelves & Drawers" category under "Storage & Organization" in the "Home & Kitchen" section. The user wants to browse products in the "Cabinets, Racks & Shelves" category. Since "Racks, Shelves & Drawers" is already a subcategory of "Storage & Organization," I will confirm with the user if this is the correct category they want to browse.
</reason>
<action>
send_msg_to_user('You are currently viewing the "Racks, Shelves & Drawers" category under "Storage & Organization." Is this the correct category you want to browse, or are you looking for a different category?')
</action>


Query: Get the order number of my most recent cancelled order 
<reason>
To get the order number of the most recent cancelled order, I need to navigate to the "My Account" section where order history is typically managed. From the current page, I can see the "My Account" link in the top right corner. I will click on the "My Account" link to proceed.
</reason>
<action>
click('227')
</action>

<reason>
To get the order number of the most recent cancelled order, I need to navigate to the "My Orders" section. From there, I can filter or sort the orders to find the most recent cancelled order. I will start by clicking on the "My Orders" link in the left sidebar.
</reason>
<action>
click('1843')
</action>

<reason>
To get the order number of the most recent cancelled order, I need to look for the order with the status "Canceled" and note its order number. From the current page, I can see that the most recent cancelled order is order number 000000170.
</reason>
<action>
send_msg_to_user('The order number of your most recent cancelled order is 000000170.')
</action>


## Summary Workflows

Workflow 1: Find all orders
<reason>
To find the date of the first purchase, I need to navigate to the order history section of the user's account. I will start by clicking on the "My Account" link.
</reason>
<action>
click('227')
</action>

<reason>
To find the date of the first purchase, I need to navigate to the "My Orders" section where the order history is listed. From there, I can look for the earliest order date. I will start by clicking on the "My Orders" link in the left sidebar.
</reason>
<action>
click('1843')
</action>

Workflow 2: Obtain order information, such as date or order number
<reason>
To find the earliest purchase date, I need to look at the "Date" column in the "Orders" table and identify the earliest date listed. The dates currently visible are: 4/27/22, 4/5/22, 3/10/22, 3/2/22, 3/2/22. The earliest date visible is 3/2/22. I will respond with this date.
</reason>
<action>
send_msg_to_user('The earliest purchase date is 3/2/2022.')
</action>

Workflow 3: Browse products in a specific (sub-)category
<reason>
To browse the products in the Cabinets, Racks & Shelves category, I need to navigate to the "Home & Kitchen" section, which likely contains the Cabinets, Racks & Shelves category. I will start by hovering over the "Home & Kitchen" menu item to reveal the subcategories.
</reason>
<action>
hover('735')
</action>

<reason>
To browse the products in the Cabinets, Racks & Shelves category, I need to navigate to the "Storage & Organization" section under the "Home & Kitchen" menu. I will start by hovering over the "Storage & Organization" menu item to reveal the subcategories.
</reason>
<action>
hover('786')
</action>

<reason>
To browse the products in the Cabinets, Racks & Shelves category, I need to click on the "Racks, Shelves & Drawers" link under the "Storage & Organization" menu. This will take me to the desired category.
</reason>
<action>
click('797')
</action>
"""
