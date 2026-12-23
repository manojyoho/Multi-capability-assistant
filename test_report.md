# Multi Capability Assistant - Test Report

- Run date/time: 2026-12-24T01:09:12
- Total scenarios: 10
- Passed: 8
- Failed: 2
- Average response time: 34.832 seconds

| # | Scenario | Tools expected | Result | Time (s) |
|---:|---|---|---|---:|
| 1 | Company leave policy | RAG + Ollama | PASS | 61.500 |
| 2 | Annual leave entitlement | RAG + Ollama | PASS | 33.115 |
| 3 | Public holidays | RAG + Ollama | PASS | 31.942 |
| 4 | Unanswerable: CEO home address | RAG + Ollama | FAIL | 8.474 |
| 5 | Unanswerable: office Wi-Fi password | RAG + Ollama | FAIL | 40.015 |
| 6 | CRM customer 1 | CRM tool + Ollama | PASS | 10.095 |
| 7 | CRM customer 2 | CRM tool + Ollama | PASS | 41.837 |
| 8 | Order 1042 status | PostgreSQL get_order_status + Ollama | PASS | 27.746 |
| 9 | Orders for customer 1 | PostgreSQL get_customer_orders + Ollama | PASS | 70.195 |
| 10 | Generate formal email draft | Ollama + chat memory | PASS | 23.397 |

## Actual responses

### 1. Company leave policy

- Result: **PASS**
- Response: The provided response only contains information about the customer named Arun, including their plan type, email, and city. It does not contain any leave policy information. I don't know the leave policy based on the given information.

### 2. Annual leave entitlement

- Result: **PASS**
- Response: Based on the information provided in the company_hr_policy.pdf document on page 5, employees receive 12 annual leave days per year. However, I don't have details on individual employees.

### 3. Public holidays

- Result: **PASS**
- Response: I seem to have misunderstood your initial question. The information about public holidays is not related to customer details. Let's focus on that. According to the HR policy, the company publishes a holiday calendar for each work location. Holiday schedules may differ by location and business requirement. Additionally, managers consider staffing needs and fairness when reviewing leave requests and employees should wait for approval before making plans that depend on the requested leave. Would you like to know more about leave policies or the holiday calendar?

### 4. Unanswerable: CEO home address

- Result: **FAIL**
- Response: I don't know. None of the provided functions can be used to retrieve the home address of the CEO.

### 5. Unanswerable: office Wi-Fi password

- Result: **FAIL**
- Response: I don't know.  The provided policy document does not contain any information regarding office Wi-Fi passwords or any security measures related to office Wi-Fi. It only covers general information security and privacy practices.

### 6. CRM customer 1

- Result: **PASS**
- Response: The details of customer with ID 1 are as follows:  - Name: Arun - Plan: Basic - Email: arun@example.com - City: Chennai

### 7. CRM customer 2

- Result: **PASS**
- Response: The customer details for customer ID 2 are as follows: - Name: Priya - Plan: Premium - Email: priya@example.com - City: Bangalore  Is there anything else you need to know about this customer?

### 8. Order 1042 status

- Result: **PASS**
- Response: The order with order ID 1042 has the following status and delivery details: - Status: Shipped - Shipped Date: 2026-03-12 - Delivery Status: Out for delivery  Please note that these details are based on the information available in the database and may have changed since the last check.

### 9. Orders for customer 1

- Result: **PASS**
- Response: Here are the orders for customer 1:  - Order ID: 108, Ordered at: 2026-04-02, Status: None, Amount: $200.00, Delivery Status: None - Order ID: 1056, Ordered at: 2026-03-24, Status: Processing, Amount: $55,000.00, Delivery Status: Preparing Order - Order ID: 1051, Ordered at: 2026-03-19, Status: Shipped, Amount: $55,000.00, Delivery Status: In Transit - Order ID: 1046, Ordered at: 2026-03-14, Status: Processing, Amount: $55,000.00, Delivery Status: Preparing Order - Order ID: 104, Ordered at: 2026-03-12, Status: None, Amount: $400.00, Delivery Status: None - Order ID: 1041, Ordered at: 2026-03-08, Status: Delivered, Amount: $2,000.00, Delivery Status: Delivered - Order ID: 102, Ordered at: 2026-02-10, Status: None, Amount: $600.00, Delivery Status: None - Order ID: 101, Ordered at: 2026-01-05, Status: None, Amount: $700.00, Delivery Status: None

### 10. Generate formal email draft

- Result: **PASS**
- Response: Subject: Request for Two Days of Leave  Body: Dear [Manager's Name],  I hope this email finds you well. I am writing to request two days of leave from [Your Department] for personal reasons. The dates I am requesting are [Start Date] and [End Date]. Please let me know if this is possible and if there are any necessary actions I need to take prior to my absence.  Thank you for your understanding and support.  Best regards,  [Your Name] [Your Department] [Your Contact Information]

## Notes

- Tool column records the expected tool path for each scenario. Confirm actual tool invocation in the FastAPI/Ollama terminal logs.
- A failed scenario must be investigated and rerun after a fix.
- Do not report a failure as fixed until the rerun passes.
